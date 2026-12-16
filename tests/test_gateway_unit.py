#!/usr/bin/env python3
"""Unit tests for inference_gateway.py against a stub llama-server.

A stdlib HTTP stub mimics llama-server's /health and /v1/chat/completions
(including slow streaming), so auth, model resolution, SSE framing,
TTFT ordering, cancellation and timeouts are tested without a real GGUF.

Run:  python -m unittest tests.test_gateway_unit -v
  or: python tests/test_gateway_unit.py
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Stub llama-server
# ---------------------------------------------------------------------------

CONTENT_CHUNKS = ["Paris", " is", " the", " capital", " of France."]
SLOW_DELAY = 0.8
FAST_DELAY = 0.05


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # silence
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            payload = {}
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return

        text = " ".join(
            str(m.get("content", "")) for m in payload.get("messages", [])
        )
        slow = "SLOW" in text
        delay = SLOW_DELAY if slow else FAST_DELAY
        model = payload.get("model", "stub-model")
        created = int(time.time())

        if not payload.get("stream"):
            if slow:
                time.sleep(0.2)
            self._send_json(200, {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris is the capital of France."},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                "timings": {"predicted_per_second": 33.3},
            })
            return

        # Streaming: chunked SSE, flushed incrementally.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def write_line(s: str):
            data = s.encode()
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def chunk_obj(delta, finish=None, extra=None):
            obj = {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if extra:
                obj.update(extra)
            return obj

        try:
            time.sleep(delay)
            write_line("data: " + json.dumps(chunk_obj({"role": "assistant"})) + "\n\n")
            for token in CONTENT_CHUNKS:
                time.sleep(delay)
                write_line("data: " + json.dumps(chunk_obj({"content": token})) + "\n\n")
            time.sleep(delay)
            write_line("data: " + json.dumps(chunk_obj({}, "stop", {
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                "timings": {"predicted_per_second": 42.0},
            })) + "\n\n")
            write_line("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


# ---------------------------------------------------------------------------
# Environment + gateway import (env must be set BEFORE importing the gateway)
# ---------------------------------------------------------------------------

_model_dir_obj = tempfile.TemporaryDirectory(prefix="aihub-gw-models-")
MODEL_DIR = _model_dir_obj.name
(_model_dir := Path(MODEL_DIR)).joinpath("SmolLM2-135M-Instruct-Q4_K_M.gguf").write_bytes(b"stub")
_model_dir.joinpath("OtherModel-Q4_K_M.gguf").write_bytes(b"stub")

_stub_server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
_stub_thread = threading.Thread(target=_stub_server.serve_forever, daemon=True)
_stub_thread.start()
STUB_BASE = f"http://127.0.0.1:{_stub_server.server_address[1]}"

TOKEN = "test-token-0123456789abcdef"
os.environ["AI_HUB_INFERENCE_TOKEN"] = TOKEN
os.environ["MODEL_DIR"] = MODEL_DIR
os.environ["DEFAULT_MODEL"] = "SmolLM2-135M-Instruct-Q4_K_M.gguf"
os.environ["LLAMA_SERVER_BASE_URL"] = STUB_BASE
os.environ["REQUEST_TIMEOUT"] = "30"

import inference_gateway as gateway  # noqa: E402
import httpx  # noqa: E402
import uvicorn  # noqa: E402

CANONICAL = "smollm2-135m-instruct"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def parse_sse_lines(lines):
    chunks = []
    for line in lines:
        if not line:
            continue
        assert line.startswith("data: "), f"bad SSE prefix: {line!r}"
        assert not line.startswith("data: data:"), f"duplicated SSE prefix: {line!r}"
        payload = line[len("data: "):]
        if payload == "[DONE]":
            chunks.append("[DONE]")
        else:
            chunks.append(json.loads(payload))
    return chunks


class GatewayAsyncTests(unittest.IsolatedAsyncioTestCase):
    """Run the gateway on a real uvicorn server (loopback HTTP).

    ASGITransport was avoided on purpose: it executes the app in the
    caller's task and buffers streamed bodies, which would hide real
    TTFT/cancellation behaviour that production clients observe.
    """

    async def asyncSetUp(self):
        config = uvicorn.Config(gateway.app, host="127.0.0.1", port=0, log_level="warning")
        self._server = uvicorn.Server(config)
        self._server_task = asyncio.create_task(self._server.serve())
        for _ in range(200):
            if self._server.started:
                break
            await asyncio.sleep(0.05)
        self.assertTrue(self._server.started, "uvicorn did not start")
        port = self._server.servers[0].sockets[0].getsockname()[1]
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=30.0
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        self._server.should_exit = True
        try:
            await asyncio.wait_for(self._server_task, timeout=15)
        except asyncio.TimeoutError:
            self._server_task.cancel()

    async def test_health_ok(self):
        resp = await self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "healthy")
        self.assertTrue(body["upstream_ready"])
        self.assertEqual(body["loaded_models"], [CANONICAL])

    async def test_auth_required_and_fail_on_wrong_token(self):
        self.assertEqual((await self.client.get("/v1/models")).status_code, 401)
        self.assertEqual(
            (await self.client.get("/v1/models", headers={"Authorization": "Bearer wrong-token-xxxxxxxx"}))
            .status_code,
            401,
        )
        resp = await self.client.get("/v1/models", headers=AUTH)
        self.assertEqual(resp.status_code, 200)
        by_id = {m["id"]: m for m in resp.json()["data"]}
        self.assertEqual(by_id[CANONICAL]["loaded"], True)
        # Catalog-only model must NOT be advertised as loaded/operational.
        self.assertEqual(by_id["othermodel-q4_k_m"]["loaded"], False)

    async def test_unknown_model_is_404(self):
        resp = await self.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "does-not-exist",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(resp.status_code, 404)

    async def test_not_loaded_model_is_503(self):
        resp = await self.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "othermodel-q4_k_m",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(resp.status_code, 503)

    async def test_non_stream_success_and_usage_passthrough(self):
        resp = await self.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": CANONICAL,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "max_tokens": 32,
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["model"], CANONICAL)
        self.assertIn("Paris", body["choices"][0]["message"]["content"])
        # Usage comes from the backend, not invented by the gateway.
        self.assertEqual(body["usage"]["total_tokens"], 18)

    async def test_stream_is_incremental_with_single_done(self):
        started = time.monotonic()
        stamped = []
        async with self.client.stream(
            "POST", "/v1/chat/completions", headers=AUTH,
            json={
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "SLOW capital of France?"}],
                "stream": True,
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            async for line in resp.aiter_lines():
                if line:
                    stamped.append((time.monotonic() - started, line))
        total = time.monotonic() - started
        chunks = parse_sse_lines([ln for _, ln in stamped])
        self.assertEqual(chunks.count("[DONE]"), 1)
        self.assertEqual(chunks[-1], "[DONE]")

        first_content_ts = None
        final_chunk = None
        content_times = []
        for (ts, _ln), chunk in zip(stamped, chunks):
            if isinstance(chunk, dict):
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    content_times.append(ts)
                if (chunk.get("choices") or [{}])[0].get("finish_reason"):
                    final_chunk = chunk
        self.assertTrue(content_times, "expected content chunks")
        first_content_ts = content_times[0]
        # True streaming: first token arrives well before generation ends.
        self.assertLess(first_content_ts, total * 0.7)
        self.assertGreater(total, 1.5)  # stub delays: proves we did not buffer
        self.assertIsNotNone(final_chunk)
        metrics = final_chunk.get("ai_hub_metrics") or {}
        self.assertIn("ttft_ms", metrics)
        self.assertEqual(metrics.get("predicted_per_second"), 42.0)

    async def test_cancel_endpoint_stops_generation(self):
        collected = []

        async def consume():
            async with self.client.stream(
                "POST", "/v1/chat/completions",
                headers={**AUTH, "X-AI-Hub-Request-Id": "cancel-test-1"},
                json={
                    "model": CANONICAL,
                    "messages": [{"role": "user", "content": "SLOW please"}],
                    "stream": True,
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        collected.append(line)

        task = asyncio.create_task(consume())
        deadline = time.monotonic() + 10
        while len(collected) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        self.assertGreaterEqual(len(collected), 3, "stream did not start")

        resp = await self.client.post("/v1/requests/cancel-test-1/cancel", headers=AUTH)
        self.assertEqual(resp.status_code, 202)
        self.assertTrue(resp.json()["cancelled"])

        await asyncio.wait_for(task, timeout=10)
        # The stream must end gracefully with a cancelled chunk + [DONE],
        # not an aborted HTTP body.
        self.assertTrue(any("cancelled_error" in ln for ln in collected), collected)
        self.assertEqual(collected[-1], "data: [DONE]")
        # Gateway is responsive and a new generation works after cancel.
        resp = await self.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": CANONICAL,
            "messages": [{"role": "user", "content": "capital of France?"}],
        })
        self.assertEqual(resp.status_code, 200)

    async def test_client_disconnect_releases_resources(self):
        async with self.client.stream(
            "POST", "/v1/chat/completions", headers=AUTH,
            json={
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "SLOW please"}],
                "stream": True,
            },
        ) as resp:
            lines = resp.aiter_lines()
            first = await asyncio.wait_for(lines.__anext__(), timeout=10)
            self.assertTrue(first.startswith("data: "))
        # Response closed early; gateway must still serve new requests.
        resp = await self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        resp = await self.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": CANONICAL,
            "messages": [{"role": "user", "content": "capital of France?"}],
        })
        self.assertEqual(resp.status_code, 200)

    async def test_stream_overall_timeout_emits_error_chunk(self):
        original = gateway.CONFIG
        gateway.CONFIG = replace(original, request_timeout=1, stream_idle_timeout=15)
        try:
            lines = []
            async with self.client.stream(
                "POST", "/v1/chat/completions", headers=AUTH,
                json={
                    "model": CANONICAL,
                    "messages": [{"role": "user", "content": "SLOW please"}],
                    "stream": True,
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        lines.append(line)
            chunks = parse_sse_lines(lines)
            dict_chunks = [c for c in chunks if isinstance(c, dict)]
            self.assertTrue(
                any(
                    (c.get("choices") or [{}])[0].get("finish_reason") == "error"
                    for c in dict_chunks
                ),
                f"expected error finish chunk, got {dict_chunks}",
            )
            self.assertEqual(chunks[-1], "[DONE]")
        finally:
            gateway.CONFIG = original


class FailClosedTests(unittest.TestCase):
    def test_missing_token_refuses_startup(self):
        env = {k: v for k, v in os.environ.items() if k != "AI_HUB_INFERENCE_TOKEN"}
        proc = subprocess.run(
            [sys.executable, "-c", "import inference_gateway"],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("AI_HUB_INFERENCE_TOKEN", proc.stderr + proc.stdout)

    def test_short_token_refuses_startup(self):
        env = dict(os.environ)
        env["AI_HUB_INFERENCE_TOKEN"] = "short"
        proc = subprocess.run(
            [sys.executable, "-c", "import inference_gateway"],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
