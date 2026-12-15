#!/usr/bin/env python3
"""
AI HUB Inference Gateway
HTTP API server that wraps the native ai-hub-runtime C library via ctypes.
Provides OpenAI-compatible endpoints for chat completions and model management.
"""

import os
import json
import asyncio
import uuid
import time
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any, AsyncGenerator
from dataclasses import dataclass, asdict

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
    default_model: str = "smollm2-135m-q4_k_m.gguf"
    inference_token: str = ""
    max_concurrent: int = 4
    request_timeout: int = 300
    log_level: str = "info"

CONFIG = GatewayConfig(
    host=os.getenv("HOST", "0.0.0.0"),
    port=int(os.getenv("PORT", "7860")),
    model_dir=os.getenv("MODEL_DIR", "/app/models"),
    default_model=os.getenv("DEFAULT_MODEL", "smollm2-135m-q4_k_m.gguf"),
    inference_token=os.getenv("AI_HUB_INFERENCE_TOKEN", ""),
    max_concurrent=int(os.getenv("MAX_CONCURRENT", "4")),
    request_timeout=int(os.getenv("REQUEST_TIMEOUT", "300")),
    log_level=os.getenv("LOG_LEVEL", "info"),
)

# ============================================================================
# Native Library Wrapper
# ============================================================================

import ctypes
import ctypes.util
from ctypes import (
    c_void_p, c_char_p, c_int, c_size_t, c_float, c_uint32,
    c_int32, c_bool, POINTER, Structure, CFUNCTYPE, CDLL
)

# Load the native library
try:
    _lib = CDLL("/usr/local/lib/libai-hub-runtime.so")
    print("[Gateway] Loaded libai-hub-runtime.so")
except OSError as e:
    print(f"[Gateway] Warning: Could not load native library: {e}")
    _lib = None

# C API type definitions
ai_hub_runtime_t = c_void_p
ai_hub_model_t = c_void_p
ai_hub_context_t = c_void_p
ai_hub_error_t = c_int

# Error codes
AI_HUB_OK = 0
AI_HUB_ERROR_INVALID_ARGUMENT = -1
AI_HUB_ERROR_OUT_OF_MEMORY = -2
AI_HUB_ERROR_LOAD_FAILED = -3
AI_HUB_ERROR_INFERENCE_FAILED = -4
AI_HUB_ERROR_UNSUPPORTED = -5

# Model types
AI_HUB_MODEL_TYPE_GGUF = 0

# Callback type for streaming
INFERENCE_CALLBACK = CFUNCTYPE(None, c_char_p, c_void_p, c_int)

# Define inference parameters structure
class ai_hub_inference_params_t(Structure):
    _fields_ = [
        ("n_ctx", c_int),
        ("n_batch", c_int),
        ("n_threads", c_int),
        ("temperature", c_float),
        ("top_p", c_float),
        ("top_k", c_int),
        ("repeat_penalty", c_float),
        ("repeat_last_n", c_int),
        ("seed", c_uint32),
        ("n_predict", c_int),
        ("n_keep", c_int),
        ("use_mmap", c_int),
        ("use_mlock", c_int),
        ("gpu_layers", c_int),
    ]

if _lib:
    # Runtime functions
    _lib.ai_hub_runtime_create.argtypes = [POINTER(ai_hub_runtime_t)]
    _lib.ai_hub_runtime_create.restype = ai_hub_error_t
    
    _lib.ai_hub_runtime_destroy.argtypes = [ai_hub_runtime_t]
    _lib.ai_hub_runtime_destroy.restype = ai_hub_error_t
    
    _lib.ai_hub_runtime_init.argtypes = [ai_hub_runtime_t, c_char_p]
    _lib.ai_hub_runtime_init.restype = ai_hub_error_t
    
    _lib.ai_hub_runtime_version.restype = c_char_p
    
    # Model functions
    _lib.ai_hub_model_load.argtypes = [ai_hub_runtime_t, c_char_p, c_int, POINTER(ai_hub_model_t)]
    _lib.ai_hub_model_load.restype = ai_hub_error_t
    
    _lib.ai_hub_model_unload.argtypes = [ai_hub_model_t]
    _lib.ai_hub_model_unload.restype = ai_hub_error_t
    
    _lib.ai_hub_model_get_info.argtypes = [ai_hub_model_t, POINTER(c_char_p)]
    _lib.ai_hub_model_get_info.restype = ai_hub_error_t
    
    # Context functions
    _lib.ai_hub_context_create.argtypes = [ai_hub_model_t, POINTER(ai_hub_inference_params_t), POINTER(ai_hub_context_t)]
    _lib.ai_hub_context_create.restype = ai_hub_error_t
    
    _lib.ai_hub_context_destroy.argtypes = [ai_hub_context_t]
    _lib.ai_hub_context_destroy.restype = ai_hub_error_t
    
    _lib.ai_hub_context_reset.argtypes = [ai_hub_context_t]
    _lib.ai_hub_context_reset.restype = ai_hub_error_t
    
    # Inference functions
    _lib.ai_hub_inference_tokenize.argtypes = [ai_hub_context_t, c_char_p, POINTER(POINTER(c_int32)), POINTER(c_size_t)]
    _lib.ai_hub_inference_tokenize.restype = ai_hub_error_t
    
    _lib.ai_hub_inference_detokenize.argtypes = [ai_hub_context_t, POINTER(c_int32), c_size_t, POINTER(c_char_p)]
    _lib.ai_hub_inference_detokenize.restype = ai_hub_error_t
    
    _lib.ai_hub_inference_generate.argtypes = [
        ai_hub_context_t,
        POINTER(c_int32), c_size_t,
        POINTER(POINTER(c_int32)), POINTER(c_size_t),
        INFERENCE_CALLBACK, c_void_p
    ]
    _lib.ai_hub_inference_generate.restype = ai_hub_error_t
    
    _lib.ai_hub_inference_embed.argtypes = [
        ai_hub_context_t,
        POINTER(c_int32), c_size_t,
        POINTER(POINTER(c_float)), POINTER(c_size_t)
    ]
    _lib.ai_hub_inference_embed.restype = ai_hub_error_t
    
    _lib.ai_hub_get_last_error.restype = c_char_p

# ============================================================================
# Runtime Manager
# ============================================================================

class RuntimeManager:
    def __init__(self):
        self._runtime: Optional[ai_hub_runtime_t] = None
        self._models: Dict[str, ai_hub_model_t] = {}
        self._contexts: Dict[str, ai_hub_context_t] = {}
        self._semaphore = asyncio.Semaphore(CONFIG.max_concurrent)
        self._initialized = False
    
    async def initialize(self):
        if self._initialized:
            return
        if not _lib:
            raise RuntimeError("Native library not loaded")
        
        runtime = ai_hub_runtime_t()
        err = _lib.ai_hub_runtime_create(ctypes.byref(runtime))
        if err != AI_HUB_OK:
            raise RuntimeError(f"Failed to create runtime: {err}")
        
        err = _lib.ai_hub_runtime_init(runtime, b"{}")
        if err != AI_HUB_OK:
            _lib.ai_hub_runtime_destroy(runtime)
            raise RuntimeError(f"Failed to init runtime: {err}")
        
        self._runtime = runtime
        self._initialized = True
        print(f"[Runtime] Initialized: {_lib.ai_hub_runtime_version().decode()}")
    
    async def load_model(self, model_name: str) -> ai_hub_model_t:
        if model_name in self._models:
            return self._models[model_name]
        
        model_path = os.path.join(CONFIG.model_dir, model_name)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = ai_hub_model_t()
        err = _lib.ai_hub_model_load(
            self._runtime,
            model_path.encode(),
            AI_HUB_MODEL_TYPE_GGUF,
            ctypes.byref(model)
        )
        if err != AI_HUB_OK:
            error_msg = _lib.ai_hub_get_last_error().decode() if _lib.ai_hub_get_last_error() else f"Error {err}"
            raise RuntimeError(f"Failed to load model: {error_msg}")
        
        self._models[model_name] = model
        print(f"[Runtime] Loaded model: {model_name}")
        return model
    
    async def create_context(self, model: ai_hub_model_t, params: Optional[ai_hub_inference_params_t] = None) -> ai_hub_context_t:
        context = ai_hub_context_t()
        params_ptr = ctypes.byref(params) if params else None
        err = _lib.ai_hub_context_create(model, params_ptr, ctypes.byref(context))
        if err != AI_HUB_OK:
            error_msg = _lib.ai_hub_get_last_error().decode() if _lib.ai_hub_get_last_error() else f"Error {err}"
            raise RuntimeError(f"Failed to create context: {error_msg}")
        return context
    
    async def tokenize(self, context: ai_hub_context_t, text: str) -> List[int]:
        tokens_ptr = POINTER(c_int32)()
        token_count = c_size_t()
        err = _lib.ai_hub_inference_tokenize(context, text.encode(), ctypes.byref(tokens_ptr), ctypes.byref(token_count))
        if err != AI_HUB_OK:
            raise RuntimeError(f"Tokenize failed: {err}")
        
        tokens = [tokens_ptr[i] for i in range(token_count.value)]
        # Free memory allocated by C
        ctypes.CDLL("libc.so.6").free(tokens_ptr)
        return tokens
    
    async def generate_stream(self, context: ai_hub_context_t, prompt_tokens: List[int]) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()
        finished = asyncio.Event()
        
        def callback(token: bytes, user_data: c_void_p, is_final: int):
            try:
                loop = asyncio.get_event_loop()
                if is_final:
                    loop.call_soon_threadsafe(finished.set)
                else:
                    loop.call_soon_threadsafe(queue.put_nowait, token.decode('utf-8', errors='ignore'))
            except Exception as e:
                print(f"[Callback] Error: {e}")
        
        c_callback = INFERENCE_CALLBACK(callback)
        
        prompt_array = (c_int32 * len(prompt_tokens))(*prompt_tokens)
        output_tokens_ptr = POINTER(c_int32)()
        output_token_count = c_size_t()
        
        def run_generation():
            try:
                err = _lib.ai_hub_inference_generate(
                    context,
                    prompt_array, len(prompt_tokens),
                    ctypes.byref(output_tokens_ptr), ctypes.byref(output_token_count),
                    c_callback, None
                )
                if err != AI_HUB_OK:
                    error_msg = _lib.ai_hub_get_last_error().decode() if _lib.ai_hub_get_last_error() else f"Error {err}"
                    asyncio.run_coroutine_threadsafe(queue.put(("__ERROR__", error_msg)), asyncio.get_event_loop())
            except Exception as e:
                asyncio.run_coroutine_threadsafe(queue.put(("__ERROR__", str(e))), asyncio.get_event_loop())
            finally:
                asyncio.run_coroutine_threadsafe(finished.set(), asyncio.get_event_loop())
        
        # Run generation in thread pool
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, run_generation)
        
        # Yield tokens as they arrive
        while not finished.is_set() or not queue.empty():
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.1)
                if isinstance(item, tuple) and item[0] == "__ERROR__":
                    raise RuntimeError(item[1])
                yield item
            except asyncio.TimeoutError:
                continue
        
        # Clean up output tokens
        if output_tokens_ptr:
            ctypes.CDLL("libc.so.6").free(output_tokens_ptr)
    
    async def cleanup_context(self, context: ai_hub_context_t):
        if context:
            _lib.ai_hub_context_destroy(context)
    
    async def cleanup_model(self, model: ai_hub_model_t):
        if model:
            _lib.ai_hub_model_unload(model)
    
    async def shutdown(self):
        for model_name, model in self._models.items():
            await self.cleanup_model(model)
        self._models.clear()
        
        if self._runtime:
            _lib.ai_hub_runtime_destroy(self._runtime)
            self._runtime = None
        self._initialized = False
        print("[Runtime] Shutdown complete")


RUNTIME_MANAGER = RuntimeManager()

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

class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[Dict[str, Any]]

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
    await RUNTIME_MANAGER.initialize()
    
    # Pre-load default model if exists
    default_model_path = os.path.join(CONFIG.model_dir, CONFIG.default_model)
    if os.path.exists(default_model_path):
        try:
            await RUNTIME_MANAGER.load_model(CONFIG.default_model)
            print(f"[Gateway] Pre-loaded default model: {CONFIG.default_model}")
        except Exception as e:
            print(f"[Gateway] Warning: Could not pre-load default model: {e}")
    
    yield
    
    # Shutdown
    print("[Gateway] Shutting down...")
    await RUNTIME_MANAGER.shutdown()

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
        "runtime_loaded": _lib is not None,
        "runtime_initialized": RUNTIME_MANAGER._initialized,
        "loaded_models": list(RUNTIME_MANAGER._models.keys()),
        "default_model": CONFIG.default_model,
    }

@app.get("/v1/models", response_model=ModelList, dependencies=[Depends(verify_token)])
async def list_models():
    models = []
    for model_name in RUNTIME_MANAGER._models.keys():
        models.append(ModelInfo(
            id=model_name,
            created=int(time.time()),
        ))
    
    # Add default model if not loaded but exists
    if CONFIG.default_model not in RUNTIME_MANAGER._models:
        default_path = os.path.join(CONFIG.model_dir, CONFIG.default_model)
        if os.path.exists(default_path):
            models.append(ModelInfo(
                id=CONFIG.default_model,
                created=int(time.time()),
            ))
    
    return ModelList(data=models)

@app.post("/v1/chat/completions", dependencies=[Depends(verify_token)])
async def chat_completions(request: ChatCompletionRequest):
    # Load model
    try:
        model = await RUNTIME_MANAGER.load_model(request.model)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model not found: {request.model}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    
    # Create inference params
    params = ai_hub_inference_params_t()
    params.temperature = request.temperature
    params.top_p = request.top_p
    params.top_k = request.top_k
    params.n_predict = request.max_tokens if request.max_tokens else -1
    params.n_ctx = 2048
    params.n_batch = 512
    params.seed = int(time.time() * 1000) % 2**32
    
    # Create context
    async with RUNTIME_MANAGER._semaphore:
        context = await RUNTIME_MANAGER.create_context(model, params)
        
        try:
            # Format messages into prompt
            prompt = format_messages(request.messages)
            
            # Tokenize
            prompt_tokens = await RUNTIME_MANAGER.tokenize(context, prompt)
            
            if request.stream:
                return EventSourceResponse(
                    stream_chat_completion(context, request.model, prompt_tokens),
                    media_type="text/event-stream"
                )
            else:
                return await generate_chat_completion(context, request.model, prompt_tokens)
        finally:
            await RUNTIME_MANAGER.cleanup_context(context)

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

async def stream_chat_completion(
    context: ai_hub_context_t,
    model: str,
    prompt_tokens: List[int]
) -> AsyncGenerator[str, None]:
    request_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())
    
    # Send initial chunk
    yield f"data: {json.dumps({\n    'id': request_id,\n    'object': 'chat.completion.chunk',\n    'created': created,\n    'model': model,\n    'choices': [{\n        'index': 0,\n        'delta': {'role': 'assistant'},\n        'finish_reason': None\n    }]\n})}\n\n"
    
    try:
        async for token in RUNTIME_MANAGER.generate_stream(context, prompt_tokens):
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
    context: ai_hub_context_t,
    model: str,
    prompt_tokens: List[int]
) -> ChatCompletionResponse:
    request_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())
    
    full_content = ""
    try:
        async for token in RUNTIME_MANAGER.generate_stream(context, prompt_tokens):
            full_content += token
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
    
    # Tokenize response to count tokens (approximate)
    completion_tokens = len(full_content.split()) * 1.3  # rough estimate
    prompt_token_count = len(prompt_tokens)
    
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
            prompt_tokens=prompt_token_count,
            completion_tokens=int(completion_tokens),
            total_tokens=prompt_token_count + int(completion_tokens)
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