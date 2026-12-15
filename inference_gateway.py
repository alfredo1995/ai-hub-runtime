#!/usr/bin/env python3
"""
AI HUB Inference Gateway
HTTP API server that wraps llama.cpp CLI for GGUF model inference.
Provides OpenAI-compatible endpoints for chat completions and model management.
"""

import os
import json
import asyncio
import uuid
import time
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any, AsyncGenerator
from dataclasses import dataclass

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Depends, Header
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class GatewayConfig:
    host: str = "0.0.0.0"
    port: int = 7860
    model_dir: str = "/app/models"
    default_model: str = "SmolLM2-135M-Instruct-Q4_K_M.gguf"
    inference_token: str = ""
    max_concurrent: int = 4
    request_timeout: int = 300
    log_level: str = "info"

CONFIG = GatewayConfig(
    host=os.getenv("HOST", "0.0.0.0"),
    port=int(os.getenv("PORT", "7860")),
    model_dir=os.getenv("MODEL_DIR", "/app/models"),
    default_model=os.getenv("DEFAULT_MODEL", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    inference_token=os.getenv("AI_HUB_INFERENCE_TOKEN", ""),
    max_concurrent=int(os.getenv("MAX_CONCURRENT", "4")),
    request_timeout=int(os.getenv("REQUEST_TIMEOUT", "300")),
    log_level=os.getenv("LOG_LEVEL", "info"),
)

# ============================================================================
# Llama.cpp CLI Wrapper
# ============================================================================

class LlamaCliWrapper:
    def __init__(self):
        self._cli_path = "/usr/local/bin/llama-completion"
        self._models: Dict[str, str] = {}
        self._semaphore = asyncio.Semaphore(CONFIG.max_concurrent)
    
    async def initialize(self):
        # Verify CLI exists
        if not os.path.exists(self._cli_path):
            raise RuntimeError(f"llama-completion not found at {self._cli_path}")
        
        # Scan for models
        self._scan_models()
        print(f"[Gateway] Found models: {list(self._models.keys())}")
        
        # Pre-load default model if exists
        if CONFIG.default_model in self._models:
            print(f"[Gateway] Default model available: {CONFIG.default_model}")
    
    def _scan_models(self):
        if os.path.exists(CONFIG.model_dir):
            for f in os.listdir(CONFIG.model_dir):
                if f.endswith(".gguf"):
                    self._models[f] = os.path.join(CONFIG.model_dir, f)
    
    def get_model_path(self, model_name: str) -> Optional[str]:
        return self._models.get(model_name)
    
    def list_models(self) -> List[str]:
        return list(self._models.keys())
    
    async def generate_stream(self, model_path: str, prompt: str, params: Dict[str, Any]) -> AsyncGenerator[str, None]:
        async with self._semaphore:
            # Build command
            cmd = [
                self._cli_path,
                "-m", model_path,
                "-c", str(params.get("n_ctx", 2048)),
                "-n", str(params.get("n_predict", -1)),
                "-t", str(params.get("n_threads", 4)),
                "--temp", str(params.get("temperature", 0.7)),
                "--top-p", str(params.get("top_p", 0.95)),
                "--top-k", str(params.get("top_k", 40)),
                "--seed", str(params.get("seed", int(time.time() * 1000) % 2**32)),
                "-p", prompt
            ]
            
            print(f"[Gateway] Running: {' '.join(cmd[:10])}...")
            
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), 
                    timeout=CONFIG.request_timeout
                )
                
                if proc.returncode != 0:
                    error_msg = stderr.decode('utf-8', errors='ignore')[-500:]
                    raise RuntimeError(f"llama-completion exited with code {proc.returncode}: {error_msg}")
                
                output = stdout.decode('utf-8', errors='ignore')
                completion = self._extract_completion(output)
                
                if not completion:
                    raise RuntimeError("llama-completion produced no output")
                
                # Stream tokens
                import re
                tokens = re.split(r'(?<=\s)', completion)
                for token in tokens:
                    if token:
                        yield token
                        await asyncio.sleep(0)  # Yield control
                        
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise RuntimeError(f"Generation timeout after {CONFIG.request_timeout}s")
    
    def _extract_completion(self, stdout: str) -> str:
        text = stdout.replace('\r\n', '\n')
        marker = '\nassistant\n'
        marker_idx = text.rfind(marker)
        if marker_idx >= 0:
            completion = text[marker_idx + len(marker):]
        else:
            completion = text
        eof_idx = completion.find('\n> EOF')
        if eof_idx >= 0:
            completion = completion[:eof_idx]
        return completion.strip()
    
    async def generate(self, model_path: str, prompt: str, params: Dict[str, Any]) -> str:
        result = ""
        async for token in self.generate_stream(model_path, prompt, params):
            result += token
        return result


LLAMA_CLI = LlamaCliWrapper()

# ============================================================================
# Pydantic Models (OpenAI Compatible)
# ============================================================================

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "ai-hub"
    permission: List[Dict] = []
    root: str = ""
    parent: Optional[str] = None

class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelInfo]

class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None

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

class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None

class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: ChatCompletionUsage

# ============================================================================
# Authentication
# ============================================================================

async def verify_token(authorization: Optional[str] = Header(None)):
    if CONFIG.inference_token:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid authorization header")
        token = authorization[7:]
        if token != CONFIG.inference_token:
            raise HTTPException(status_code=401, detail="Invalid token")
    return True

# ============================================================================
# FastAPI Application
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[Gateway] Starting AI HUB Inference Gateway...")
    await LLAMA_CLI.initialize()
    yield
    # Shutdown
    print("[Gateway] Shutting down...")

app = FastAPI(
    title="AI HUB Inference Gateway",
    description="OpenAI-compatible API for local GGUF model inference via llama.cpp",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "ai-hub-inference-gateway",
        "version": "0.1.0",
        "cli_available": os.path.exists(LLAMA_CLI._cli_path),
        "loaded_models": LLAMA_CLI.list_models(),
        "default_model": CONFIG.default_model,
    }

@app.get("/v1/models", response_model=ModelList, dependencies=[Depends(verify_token)])
async def list_models():
    models = []
    for model_name in LLAMA_CLI.list_models():
        models.append(ModelInfo(
            id=model_name,
            created=int(time.time()),
        ))
    
    # Add default model if not loaded but exists
    if CONFIG.default_model not in LLAMA_CLI._models:
        default_path = os.path.join(CONFIG.model_dir, CONFIG.default_model)
        if os.path.exists(default_path):
            models.append(ModelInfo(
                id=CONFIG.default_model,
                created=int(time.time()),
            ))
    
    return ModelList(data=models)

def format_messages(messages: List[ChatMessage]) -> str:
    """Format chat messages into a prompt string."""
    prompt_parts = []
    for msg in messages:
        if msg.role == "system":
            prompt_parts.append(f"<|system|>\n{msg.content}")
        elif msg.role == "user":
            prompt_parts.append(f"<|user|>\n{msg.content}")
        elif msg.role == "assistant":
            prompt_parts.append(f"<|assistant|>\n{msg.content}")
    prompt_parts.append("<|assistant|>\n")
    return "\n".join(prompt_parts)

@app.post("/v1/chat/completions", dependencies=[Depends(verify_token)])
async def chat_completions(request: ChatCompletionRequest):
    # Find model
    model_path = LLAMA_CLI.get_model_path(request.model)
    if not model_path:
        # Try default model
        model_path = LLAMA_CLI.get_model_path(CONFIG.default_model)
        if not model_path:
            raise HTTPException(status_code=404, detail=f"Model not found: {request.model}")
    
    # Create inference params
    params = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "n_predict": request.max_tokens if request.max_tokens else -1,
        "n_ctx": 2048,
        "n_threads": 4,
        "seed": int(time.time() * 1000) % 2**32,
    }
    
    # Format prompt
    prompt = format_messages(request.messages)
    
    if request.stream:
        return EventSourceResponse(
            stream_chat_completion(request.model, prompt, params),
            media_type="text/event-stream"
        )
    else:
        return await generate_chat_completion(request.model, prompt, params)

async def stream_chat_completion(
    model: str,
    prompt: str,
    params: Dict[str, Any]
) -> AsyncGenerator[str, None]:
    request_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())
    
    # Send initial chunk
    initial_chunk = {
        'id': request_id,
        'object': 'chat.completion.chunk',
        'created': created,
        'model': model,
        'choices': [{
            'index': 0,
            'delta': {'role': 'assistant'},
            'finish_reason': None
        }]
    }
    yield f"data: {json.dumps(initial_chunk)}\n\n"
    
    try:
        async for token in LLAMA_CLI.generate_stream(model, prompt, params):
            chunk = {
                'id': request_id,
                'object': 'chat.completion.chunk',
                'created': created,
                'model': model,
                'choices': [{
                    'index': 0,
                    'delta': {'content': token},
                    'finish_reason': None
                }]
            }
            yield f"data: {json.dumps(chunk)}\n\n"
    except Exception as e:
        error_chunk = {
            'id': request_id,
            'object': 'chat.completion.chunk',
            'created': created,
            'model': model,
            'choices': [{
                'index': 0,
                'delta': {},
                'finish_reason': 'error'
            }],
            'error': str(e)
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"
    
    # Send final chunk
    final_chunk = {
        'id': request_id,
        'object': 'chat.completion.chunk',
        'created': created,
        'model': model,
        'choices': [{
            'index': 0,
            'delta': {},
            'finish_reason': 'stop'
        }]
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"

async def generate_chat_completion(
    model: str,
    prompt: str,
    params: Dict[str, Any]
) -> ChatCompletionResponse:
    request_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())
    
    full_content = await LLAMA_CLI.generate(model, prompt, params)
    
    # Approximate token counts
    completion_tokens = len(full_content.split()) * 1.3
    prompt_token_count = len(prompt.split()) * 1.3
    
    return ChatCompletionResponse(
        id=request_id,
        created=created,
        model=model,
        choices=[ChatCompletionChoice(
            index=0,
            message=ChatMessage(role="assistant", content=full_content),
            finish_reason="stop"
        )],
        usage=ChatCompletionUsage(
            prompt_tokens=int(prompt_token_count),
            completion_tokens=int(completion_tokens),
            total_tokens=int(prompt_token_count + completion_tokens)
        )
    )

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "inference_gateway:app",
        host=CONFIG.host,
        port=CONFIG.port,
        log_level=CONFIG.log_level,
        reload=False,
    )