#!/usr/bin/env python3
"""
AI HUB Inference Gateway (ETAPA 03.3)

Authenticated, OpenAI-compatible HTTP gateway in front of a *persistent*
llama-server subprocess (llama.cpp built from the ai-hub-mirror-llama-cpp
mirror). The GGUF is loaded once at startup by llama-server; chat requests
are proxied to it, so streaming is genuinely incremental (first chunk is
forwarded as soon as llama-server emits it) and client disconnects /
authenticated cancellations abort the upstream generation.

Security posture (fail-closed):
- Startup refuses to run without AI_HUB_INFERENCE_TOKEN (>= 16 chars).
- Every /v1/* endpoint requires `Authorization: Bearer <token>`, compared
  with hmac.compare_digest. Tokens are never logged.
- llama-server binds to 127.0.0.1 only and is protected by a separate
  per-process internal API key generated at startup.
- CORS is disabled by default (server-to-server API); enable explicitly
  with CORS_ALLOWED_ORIGINS.
- Unknown models return 404, known-but-not-loaded models return 503.
  A requested model is never silently replaced by another one.
"""

from __future__ import annotations

import asyncio
import collections
import hmac
import json
import logging
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("ai_hub_gateway")

TOKEN_MIN_LENGTH = 16
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
GATEWAY_VERSION = "0.2.0"

# Canonical model ids (must match @ai-hub/models ModelRegistry in ai-hub).
# Keys are accepted aliases (filename, legacy ids); the gateway always
# resolves to the canonical id and reports that id back to clients.
MODEL_ALIASES: Dict[str, str] = {
    "SmolLM2-135M-Instruct-Q4_K_M.gguf": "smollm2-135m-instruct",
    "smollm2-135m-instruct": "smollm2-135m-instruct",
    "smollm2-135m-q4_k_m": "smollm2-135m-instruct",  # legacy RemoteProvider id
    "SmolLM2-135M-Instruct-Q4_K_M": "smollm2-135m-instruct",
}


def canonical_model_id(name_or_filename: str) -> str:
    """Map a filename / legacy id to the canonical registry id."""
    key = name_or_filename.strip()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    stem = key[:-5] if key.lower().endswith(".gguf") else key
    return MODEL_ALIASES.get(stem, stem.lower())


# ============================================================================
# Configuration (fail-closed)
# ============================================================================


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"Environment variable {name} must be an integer") from exc


@dataclass(frozen=True)
class GatewayConfig:
    host: str
    port: int
    model_dir: str
    default_model: str
    inference_token: str
    max_concurrent: int
    request_timeout: int
    stream_idle_timeout: int
    queue_timeout: int
    llama_server_bin: str
    llama_server_port: int
    llama_server_base_url: Optional[str]  # set => external llama-server (tests/dev)
    llama_server_api_key: str
    llama_ctx_size: int
    llama_threads: int
    llama_parallel: int
    llama_startup_timeout: int
    cors_allowed_origins: List[str]


def load_config() -> GatewayConfig:
    token = os.getenv("AI_HUB_INFERENCE_TOKEN", "").strip()
    if len(token) < TOKEN_MIN_LENGTH:
        # Fail closed: never serve inference without a real credential.
        raise SystemExit(
            "AI_HUB_INFERENCE_TOKEN is required (minimum "
            f"{TOKEN_MIN_LENGTH} characters); refusing to start an "
            "unauthenticated inference gateway"
        )

    parallel = _env_int("LLAMA_PARALLEL", 2)
    if parallel < 1:
        raise SystemExit("LLAMA_PARALLEL must be >= 1")
    max_concurrent = _env_int("MAX_CONCURRENT", parallel)

    threads = _env_int("LLAMA_THREADS", 0)
    if threads < 1:
        threads = max(1, min(4, os.cpu_count() or 1))

    origins_raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    cors_origins = [o.strip() for o in origins_raw.split(",") if o.strip()]

    return GatewayConfig(
        host=os.getenv("HOST", "0.0.0.0"),
        port=_env_int("PORT", 7860),
        model_dir=os.getenv("MODEL_DIR", "/app/models"),
        default_model=os.getenv("DEFAULT_MODEL", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
        inference_token=token,
        max_concurrent=max(1, max_concurrent),
        request_timeout=_env_int("REQUEST_TIMEOUT", 180),
        stream_idle_timeout=_env_int("STREAM_IDLE_TIMEOUT", 60),
        queue_timeout=_env_int("QUEUE_TIMEOUT", 30),
        llama_server_bin=os.getenv("LLAMA_SERVER_BIN", "/usr/local/bin/llama-server"),
        llama_server_port=_env_int("LLAMA_SERVER_PORT", 18080),
        llama_server_base_url=os.getenv("LLAMA_SERVER_BASE_URL") or None,
        llama_server_api_key=os.getenv("LLAMA_SERVER_API_KEY") or secrets.token_hex(32),
        llama_ctx_size=_env_int("LLAMA_CTX_SIZE", 2048),
        llama_threads=threads,
        llama_parallel=parallel,
        llama_startup_timeout=_env_int("LLAMA_STARTUP_TIMEOUT", 180),
        cors_allowed_origins=cors_origins,
    )


CONFIG = load_config()


# ============================================================================
# Model catalog
# ============================================================================


@dataclass(frozen=True)
class ModelEntry:
    canonical_id: str
    filename: str
    path: str
    loaded: bool


class ModelCatalog:
    def __init__(self, model_dir: str, default_model: str):
        self._entries: Dict[str, ModelEntry] = {}  # canonical_id -> entry
        self._alias_to_canonical: Dict[str, str] = {}
        directory = Path(model_dir)
        if directory.is_dir():
            for path in sorted(directory.glob("*.gguf")):
                canonical = canonical_model_id(path.name)
                if canonical in self._entries:
                    logger.warning("duplicate model id %s (%s) ignored", canonical, path.name)
                    continue
                self._entries[canonical] = ModelEntry(
                    canonical_id=canonical,
                    filename=path.name,
                    path=str(path),
                    loaded=False,
                )
                self._alias_to_canonical[path.name] = canonical
                self._alias_to_canonical[path.stem] = canonical
                self._alias_to_canonical[canonical] = canonical
        for alias, canonical in MODEL_ALIASES.items():
            if canonical in self._entries:
                self._alias_to_canonical[alias] = canonical

        default_canonical = self.resolve(default_model)
        if default_canonical is None:
            available = [e.filename for e in self._entries.values()]
            raise RuntimeError(
                f"DEFAULT_MODEL '{default_model}' not found in {model_dir} "
                f"(available: {available}); refusing to substitute another model"
            )
        entry = self._entries[default_canonical]
        self._entries[default_canonical] = ModelEntry(
            canonical_id=entry.canonical_id,
            filename=entry.filename,
            path=entry.path,
            loaded=True,
        )
        self.loaded_entry = self._entries[default_canonical]

    def resolve(self, requested: str) -> Optional[str]:
        """Resolve a requested id/filename/alias to a canonical id, or None."""
        if requested in self._alias_to_canonical:
            return self._alias_to_canonical[requested]
        canonical = canonical_model_id(requested)
        if canonical in self._entries:
            return canonical
        return None

    def get_model_path(self, requested: str) -> Optional[str]:
        canonical = self.resolve(requested)
        if canonical is None:
            return None
        return self._entries[canonical].path

    def get_entry(self, requested: str) -> Optional[ModelEntry]:
        canonical = self.resolve(requested)
        return self._entries.get(canonical) if canonical else None

    def list_entries(self) -> List[ModelEntry]:
        return list(self._entries.values())


# ============================================================================
# Persistent llama-server lifecycle
# ============================================================================


class LlamaServerManager:
    def __init__(self, config: GatewayConfig, catalog: ModelCatalog):
        self._config = config
        self._catalog = catalog
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._log_tail: collections.deque = collections.deque(maxlen=300)
        self._client: Optional[httpx.AsyncClient] = None

        if config.llama_server_base_url:
            self.base_url = config.llama_server_base_url.rstrip("/")
            self._external = True
        else:
            self.base_url = f"http://127.0.0.1:{config.llama_server_port}"
            self._external = False

    # -- HTTP client ------------------------------------------------------
    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("llama-server client not initialized")
        return self._client

    def upstream_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._config.llama_server_api_key:
            headers["Authorization"] = f"Bearer {self._config.llama_server_api_key}"
        return headers

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        timeout = httpx.Timeout(
            connect=10.0,
            read=float(max(self._config.request_timeout, 1)),
            write=10.0,
            pool=10.0,
        )
        limits = httpx.Limits(
            max_connections=self._config.max_concurrent + 4,
            max_keepalive_connections=self._config.max_concurrent + 2,
        )
        self._client = httpx.AsyncClient(timeout=timeout, limits=limits)

        if not self._external:
            await self._spawn()
        await self._wait_ready()
        logger.info(
            "llama-server ready (model=%s, external=%s)",
            self._catalog.loaded_entry.canonical_id,
            self._external,
        )

    async def _spawn(self) -> None:
        cfg = self._config
        entry = self._catalog.loaded_entry
        binary = cfg.llama_server_bin
        if not Path(binary).is_file():
            raise RuntimeError(f"llama-server binary not found at {binary}")
        if not Path(entry.path).is_file():
            raise RuntimeError(f"GGUF model file not found at {entry.path}")

        cmd = [
            binary,
            "-m", entry.path,
            "--host", "127.0.0.1",
            "--port", str(cfg.llama_server_port),
            "-c", str(cfg.llama_ctx_size),
            "-t", str(cfg.llama_threads),
            "--parallel", str(cfg.llama_parallel),
            "--alias", entry.canonical_id,
            "--jinja",
            "--no-webui",
            "--api-key", cfg.llama_server_api_key,
        ]
        logger.info(
            "starting llama-server model=%s ctx=%s threads=%s parallel=%s",
            entry.canonical_id, cfg.llama_ctx_size, cfg.llama_threads, cfg.llama_parallel,
        )
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._drain_task = asyncio.create_task(self._drain_output())

    async def _drain_output(self) -> None:
        """Continuously drain llama-server stdout/stderr.

        Prevents the child from blocking on a full pipe (classic
        communicate()-style deadlock) and keeps a bounded log tail for
        startup-failure diagnostics.
        """
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="ignore").rstrip()
                if text:
                    self._log_tail.append(text)
                    logger.info("[llama-server] %s", text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("llama-server output drain ended: %s", exc)

    async def _wait_ready(self) -> None:
        deadline = time.monotonic() + self._config.llama_startup_timeout
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.returncode is not None:
                tail = "\n".join(list(self._log_tail)[-20:])
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}:\n{tail}"
                )
            try:
                resp = await self.client.get(
                    f"{self.base_url}/health",
                    headers=self.upstream_headers(),
                    timeout=2.0,
                )
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.5)
        tail = "\n".join(list(self._log_tail)[-20:])
        raise RuntimeError(
            f"llama-server did not become ready within "
            f"{self._config.llama_startup_timeout}s:\n{tail}"
        )

    async def is_ready(self) -> bool:
        if self._proc is not None and self._proc.returncode is not None:
            return False
        try:
            resp = await self.client.get(
                f"{self.base_url}/health",
                headers=self.upstream_headers(),
                timeout=2.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    async def stop(self) -> None:
        if self._drain_task is not None:
            self._drain_task.cancel()
            try:
                await self._drain_task
            except (asyncio.CancelledError, Exception):
                pass
            self._drain_task = None
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None


# ============================================================================
# Active request registry (cancellation support)
# ============================================================================


@dataclass
class CancelHandle:
    """One-shot cancellation signal for an in-flight generation."""

    event: asyncio.Event = field(default_factory=asyncio.Event)

    def cancel(self) -> None:
        self.event.set()


class ActiveRequests:
    """Registry keyed by the client correlation id (X-AI-Hub-Request-Id).

    Cancellation is signalled through an Event (not task.cancel()) so an
    explicit cancel can still finish the SSE response gracefully with a
    `cancelled` chunk + [DONE]. Genuine client disconnects are handled
    separately: the framework cancels the response task, the generator
    unwinds, and the upstream httpx stream is closed, which aborts the
    llama-server generation slot.
    """

    def __init__(self) -> None:
        self._handles: Dict[str, CancelHandle] = {}

    def register(self, request_id: str) -> CancelHandle:
        handle = CancelHandle()
        self._handles[request_id] = handle
        return handle

    def unregister(self, request_id: str) -> None:
        self._handles.pop(request_id, None)

    def cancel(self, request_id: str) -> bool:
        handle = self._handles.get(request_id)
        if handle is None:
            return False
        handle.cancel()
        return True

    def active_ids(self) -> List[str]:
        return list(self._handles.keys())


ACTIVE_REQUESTS = ActiveRequests()


# ============================================================================
# FastAPI application
# ============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog = ModelCatalog(CONFIG.model_dir, CONFIG.default_model)
    manager = LlamaServerManager(CONFIG, catalog)
    app.state.catalog = catalog
    app.state.manager = manager
    app.state.semaphore = asyncio.Semaphore(CONFIG.max_concurrent)
    await manager.start()
    try:
        yield
    finally:
        await manager.stop()


app = FastAPI(
    title="AI HUB Inference Gateway",
    description=(
        "Authenticated OpenAI-compatible gateway over a persistent "
        "llama-server (GGUF loaded once). Streaming is incremental."
    ),
    version=GATEWAY_VERSION,
    lifespan=lifespan,
)

if CONFIG.cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CONFIG.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-AI-Hub-Request-Id"],
    )


async def verify_token(authorization: Optional[str] = Header(None)) -> bool:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    presented = authorization[len("Bearer "):].strip()
    if not presented or not hmac.compare_digest(presented, CONFIG.inference_token):
        raise HTTPException(status_code=401, detail="Invalid token")
    return True


def _request_correlation_id(request: Request) -> str:
    supplied = request.headers.get("X-AI-Hub-Request-Id", "")
    if supplied and REQUEST_ID_RE.match(supplied):
        return supplied
    return f"req-{uuid.uuid4().hex}"


class ChatMessage(BaseModel):
    role: str
    content: Any  # str, or OpenAI content parts (text-only models: text parts)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 40
    max_tokens: Optional[int] = None
    stream: bool = False
    stop: Optional[List[str]] = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: Optional[int] = None


def normalize_messages(messages: List[ChatMessage]) -> List[Dict[str, str]]:
    """Normalize messages to plain text for llama-server's chat template.

    llama-server applies the GGUF model's own jinja chat template
    (SmolLM2-Instruct ships one in GGUF metadata), so the gateway must NOT
    hand-format <|system|>/ChatML strings itself.
    """
    normalized: List[Dict[str, str]] = []
    for msg in messages:
        if isinstance(msg.content, str):
            text = msg.content
        elif isinstance(msg.content, list):
            parts: List[str] = []
            for part in msg.content:
                if not isinstance(part, dict):
                    raise HTTPException(status_code=422, detail="Invalid content part")
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    parts.append(str(part.get("text", "")))
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported content part type '{ptype}': model is text-only",
                    )
            text = "".join(parts)
        else:
            raise HTTPException(status_code=422, detail="Message content must be text")
        normalized.append({"role": msg.role, "content": text})
    return normalized


def _resolve_loaded_entry(requested_model: str) -> ModelEntry:
    catalog: ModelCatalog = app.state.catalog
    # P0: resolve the GGUF path via the catalog BEFORE any generation and
    # never silently substitute another model for the requested one.
    entry = catalog.get_entry(requested_model)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Model not found: {requested_model}",
                    "type": "model_not_found",
                    "code": "model_not_found",
                }
            },
        )
    if not entry.loaded or not Path(entry.path).is_file():
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "message": f"Model not loaded: {entry.canonical_id}",
                    "type": "model_not_loaded",
                    "code": "model_not_loaded",
                }
            },
        )
    return entry


async def _acquire_slot() -> None:
    semaphore: asyncio.Semaphore = app.state.semaphore
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=CONFIG.queue_timeout)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": "Inference capacity saturated; retry later",
                    "type": "rate_limit_error",
                    "code": "queue_timeout",
                }
            },
        )


def _build_upstream_payload(
    entry: ModelEntry,
    req: ChatCompletionRequest,
    messages: List[Dict[str, str]],
    stream: bool,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": entry.canonical_id,
        "messages": messages,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "stream": stream,
        "cache_prompt": False,
    }
    if req.max_tokens is not None:
        payload["max_tokens"] = req.max_tokens
    if req.stop:
        payload["stop"] = req.stop
    if req.presence_penalty:
        payload["presence_penalty"] = req.presence_penalty
    if req.frequency_penalty:
        payload["frequency_penalty"] = req.frequency_penalty
    if req.seed is not None:
        payload["seed"] = req.seed
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def _sse_error_chunk(request_id: str, model: str, created: int, message: str, error_type: str) -> str:
    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        "error": {"message": message, "type": error_type},
    }
    return f"data: {json.dumps(chunk)}\n\n"


@app.get("/health")
async def health():
    manager: LlamaServerManager = app.state.manager
    ready = await manager.is_ready()
    payload = {
        "status": "healthy" if ready else "degraded",
        "service": "ai-hub-inference-gateway",
        "version": GATEWAY_VERSION,
        "upstream_ready": ready,
        "loaded_models": [app.state.catalog.loaded_entry.canonical_id],
        "active_requests": len(ACTIVE_REQUESTS.active_ids()),
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/")
async def root():
    return {"service": "ai-hub-inference-gateway", "version": GATEWAY_VERSION, "status": "ok"}


@app.get("/v1/models", dependencies=[Depends(verify_token)])
async def list_models():
    data = []
    for entry in app.state.catalog.list_entries():
        data.append(
            {
                "id": entry.canonical_id,
                "object": "model",
                "created": int(Path(entry.path).stat().st_mtime) if Path(entry.path).exists() else 0,
                "owned_by": "ai-hub",
                # Additive field: only the model actually loaded by
                # llama-server is operational; catalog-only entries are not.
                "loaded": entry.loaded,
            }
        )
    return {"object": "list", "data": data}


@app.post("/v1/requests/{request_id}/cancel", dependencies=[Depends(verify_token)])
async def cancel_request(request_id: str):
    cancelled = ACTIVE_REQUESTS.cancel(request_id)
    return JSONResponse(
        status_code=202,
        content={
            "request_id": request_id,
            "cancelled": cancelled,
            "active_requests": ACTIVE_REQUESTS.active_ids(),
        },
    )


async def _stream_upstream(
    entry: ModelEntry,
    payload: Dict[str, Any],
    correlation_id: str,
) -> AsyncGenerator[str, None]:
    """Incrementally forward llama-server SSE chunks as they are produced."""
    manager: LlamaServerManager = app.state.manager
    semaphore: asyncio.Semaphore = app.state.semaphore
    request_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())
    started = time.monotonic()
    ttft_ms: Optional[float] = None
    chunk_count = 0
    done_seen = False
    error_message: Optional[str] = None
    error_type = "gateway_error"

    handle = ACTIVE_REQUESTS.register(correlation_id)
    try:
        async with manager.client.stream(
            "POST",
            f"{manager.base_url}/v1/chat/completions",
            json=payload,
            headers=manager.upstream_headers(),
        ) as upstream:
            if upstream.status_code != 200:
                body = (await upstream.aread()).decode("utf-8", errors="ignore")[:1000]
                logger.warning("upstream stream failed status=%s", upstream.status_code)
                yield _sse_error_chunk(
                    request_id, entry.canonical_id, created,
                    f"inference backend error (HTTP {upstream.status_code}): {body}",
                    "backend_error",
                )
                yield "data: [DONE]\n\n"
                return

            lines = upstream.aiter_lines().__aiter__()
            while True:
                if time.monotonic() - started > CONFIG.request_timeout:
                    error_message = (
                        f"generation timed out after {CONFIG.request_timeout}s"
                    )
                    error_type = "timeout_error"
                    break
                # Race the next upstream line against explicit cancellation
                # and the idle timeout.
                read_task = asyncio.ensure_future(lines.__anext__())
                cancel_task = asyncio.ensure_future(handle.event.wait())
                try:
                    done, _pending = await asyncio.wait(
                        {read_task, cancel_task},
                        timeout=CONFIG.stream_idle_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    # Client disconnect: unwind; the async-with exit closes
                    # the upstream stream and aborts the generation slot.
                    read_task.cancel()
                    cancel_task.cancel()
                    raise
                if not done:
                    read_task.cancel()
                    cancel_task.cancel()
                    await asyncio.gather(read_task, cancel_task, return_exceptions=True)
                    error_message = (
                        f"generation timed out: no chunk for {CONFIG.stream_idle_timeout}s"
                    )
                    error_type = "timeout_error"
                    break
                if cancel_task in done and handle.event.is_set():
                    read_task.cancel()
                    await asyncio.gather(read_task, return_exceptions=True)
                    error_message = "generation cancelled"
                    error_type = "cancelled_error"
                    break
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)
                try:
                    line = read_task.result()
                except StopAsyncIteration:
                    break

                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    done_seen = True
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    logger.warning("upstream sent malformed SSE chunk (dropped): %.120s", data_str)
                    continue

                chunk["model"] = entry.canonical_id
                chunk_count += 1

                choices = chunk.get("choices") or []
                first_choice = choices[0] if choices else {}
                delta = (
                    (first_choice.get("delta") or {}).get("content")
                    if isinstance(first_choice, dict)
                    else None
                )
                if ttft_ms is None and delta:
                    ttft_ms = (time.monotonic() - started) * 1000.0

                finish_reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
                if finish_reason:
                    total_ms = (time.monotonic() - started) * 1000.0
                    metrics: Dict[str, Any] = {
                        "total_ms": round(total_ms, 1),
                        "chunks": chunk_count,
                    }
                    if ttft_ms is not None:
                        metrics["ttft_ms"] = round(ttft_ms, 1)
                    timings = chunk.get("timings")
                    if isinstance(timings, dict) and timings.get("predicted_per_second") is not None:
                        metrics["predicted_per_second"] = timings["predicted_per_second"]
                    chunk["ai_hub_metrics"] = metrics

                yield f"data: {json.dumps(chunk)}\n\n"
    except asyncio.CancelledError:
        # Client disconnect: closing the httpx stream (context exit above)
        # aborts the upstream generation slot.
        logger.info(
            "generation cancelled request=%s elapsed_ms=%.1f chunks=%s",
            correlation_id, (time.monotonic() - started) * 1000.0, chunk_count,
        )
        raise
    except httpx.HTTPError as exc:
        error_message = f"inference backend unreachable: {exc.__class__.__name__}"
        error_type = "backend_error"
        logger.warning("upstream stream error: %s", exc.__class__.__name__)
    finally:
        ACTIVE_REQUESTS.unregister(correlation_id)
        semaphore.release()

    total_ms = (time.monotonic() - started) * 1000.0
    logger.info(
        "generation_complete model=%s ttft_ms=%s total_ms=%.1f chunks=%s error=%s",
        entry.canonical_id,
        round(ttft_ms, 1) if ttft_ms is not None else None,
        total_ms,
        chunk_count,
        error_message,
    )

    if error_message is not None:
        yield _sse_error_chunk(request_id, entry.canonical_id, created, error_message, error_type)
        yield "data: [DONE]\n\n"
    elif not done_seen:
        yield _sse_error_chunk(
            request_id, entry.canonical_id, created,
            "inference backend closed the stream prematurely", "backend_error",
        )
        yield "data: [DONE]\n\n"
    else:
        yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions", dependencies=[Depends(verify_token)])
async def chat_completions(req: ChatCompletionRequest, request: Request):
    entry = _resolve_loaded_entry(req.model)
    messages = normalize_messages(req.messages)
    correlation_id = _request_correlation_id(request)

    await _acquire_slot()

    if req.stream:
        payload = _build_upstream_payload(entry, req, messages, stream=True)
        return StreamingResponse(
            _stream_upstream(entry, payload, correlation_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-AI-Hub-Request-Id": correlation_id,
            },
        )

    # Non-streaming path.
    manager: LlamaServerManager = app.state.manager
    semaphore: asyncio.Semaphore = app.state.semaphore
    payload = _build_upstream_payload(entry, req, messages, stream=False)
    started = time.monotonic()
    handle = ACTIVE_REQUESTS.register(correlation_id)
    try:
        post_task = asyncio.ensure_future(
            manager.client.post(
                f"{manager.base_url}/v1/chat/completions",
                json=payload,
                headers=manager.upstream_headers(),
                timeout=float(CONFIG.request_timeout),
            )
        )
        cancel_task = asyncio.ensure_future(handle.event.wait())
        done, _pending = await asyncio.wait(
            {post_task, cancel_task},
            timeout=float(CONFIG.request_timeout),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            post_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(post_task, cancel_task, return_exceptions=True)
            raise HTTPException(
                status_code=504,
                detail={"error": {"message": "inference backend timed out", "type": "timeout_error"}},
            )
        if post_task in done:
            cancel_task.cancel()
            await asyncio.gather(cancel_task, return_exceptions=True)
            try:
                upstream = post_task.result()
            except httpx.TimeoutException:
                raise HTTPException(
                    status_code=504,
                    detail={"error": {"message": "inference backend timed out", "type": "timeout_error"}},
                )
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502,
                    detail={"error": {"message": f"inference backend unreachable: {exc.__class__.__name__}", "type": "backend_error"}},
                )
        else:
            # Explicit cancellation via /v1/requests/{id}/cancel.
            post_task.cancel()
            await asyncio.gather(post_task, return_exceptions=True)
            return JSONResponse(
                status_code=499,
                content={
                    "error": {
                        "message": "generation cancelled",
                        "type": "cancelled_error",
                        "code": "cancelled",
                    }
                },
            )
    finally:
        ACTIVE_REQUESTS.unregister(correlation_id)
        semaphore.release()

    total_ms = (time.monotonic() - started) * 1000.0
    if upstream.status_code != 200:
        logger.warning("upstream request failed status=%s", upstream.status_code)
        return JSONResponse(
            status_code=upstream.status_code,
            content={
                "error": {
                    "message": upstream.text[:1000],
                    "type": "backend_error",
                }
            },
        )

    try:
        body = upstream.json()
    except ValueError:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": "inference backend returned invalid JSON", "type": "backend_error"}},
        )
    body["model"] = entry.canonical_id
    body["ai_hub_metrics"] = {"total_ms": round(total_ms, 1)}
    logger.info(
        "generation_complete model=%s total_ms=%.1f (non-stream)",
        entry.canonical_id, total_ms,
    )
    return JSONResponse(status_code=200, content=body)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=CONFIG.host,
        port=CONFIG.port,
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
