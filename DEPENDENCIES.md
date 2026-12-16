# AI HUB Runtime — Runtime Nativo e Inferência

> **Runtime nativo para inferência de modelos GGUF via llama.cpp**
> Arquitetura: AI HUB Core → Native Adapter → Biblioteca compilada → Modelo GGUF

---

## Estrutura do Projeto

```
ai-hub-runtime/
├── CMakeLists.txt                 # Build system principal
├── cmake/
│   ├── FindLLAMA.cpp.cmake        # Find module para llama.cpp
│   └── AIHubRuntimeConfig.cmake   # Config para instalação
├── include/
│   └── ai-hub/
│       ├── runtime.h              # C API pública
│       ├── inference.h            # Contrato de inferência
│       ├── model.h                # Contrato de modelo
│       ├── types.h                # Tipos compartilhados
│       └── error.h                # Códigos de erro
├── src/
│   ├── native/
│   │   ├── CMakeLists.txt
│   │   ├── runtime.cpp            # Implementação do runtime nativo
│   │   ├── model_loader.cpp       # Carregamento de modelos GGUF
│   │   ├── inference_engine.cpp   # Motor de inferência
│   │   ├── context_manager.cpp    # Gerenciamento de contextos
│   │   └── memory_manager.cpp     # Gerenciamento de memória
│   ├── adapter/
│   │   ├── CMakeLists.txt
│   │   ├── native_adapter.cpp     # Adapter C++ → C API
│   │   └── inference_adapter.cpp  # Adapter para InferenceEngine contract
│   └── bindings/
│       ├── CMakeLists.txt
│       ├── nodejs/                # Node.js N-API bindings (futuro)
│       ├── python/                # Python CFFI bindings (futuro)
│       └── wasm/                  # WebAssembly bindings (futuro)
├── tests/
│   ├── CMakeLists.txt
│   ├── test_runtime.cpp           # Testes do runtime
│   ├── test_model_loading.cpp     # Testes de carregamento
│   ├── test_inference.cpp         # Testes de inferência
│   └── test_memory.cpp            # Testes de memória
├── scripts/
│   ├── build.sh                   # Script de build Linux
│   ├── build_windows.bat          # Script de build Windows
│   ├── test.sh                    # Script de testes
│   ├── package.sh                 # Empacotamento de artefatos
│   └── checksum.sh                # Geração de checksums
├── models/                        # Modelos de teste (download separado)
├── artifacts/                     # Artefatos de build (gitignored)
├── DEPENDENCIES.md                # Manifesto de dependências
├── LICENSE                        # Licença proprietária
├── README.md
└── PROJECT_STATUS.md
```

---

## CMakeLists.txt Principal

```cmake
cmake_minimum_required(VERSION 3.20)
project(ai-hub-runtime
    VERSION 0.1.0
    LANGUAGES C CXX
    DESCRIPTION "AI HUB Native Runtime for GGUF Inference"
)

# Políticas modernas do CMake
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Configurações de build
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug/Release/RelWithDebInfo/MinSizeRel)")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Opções
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BUILD_STATIC_LIBS "Build static libraries" OFF)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_BINDINGS "Build language bindings" OFF)
option(USE_CUDA "Enable CUDA support" OFF)
option(USE_METAL "Enable Metal support" OFF)
option(USE_VULKAN "Enable Vulkan support" OFF)
option(USE_OPENCL "Enable OpenCL support" OFF)

# Diretórios
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Encontrar llama.cpp (do nosso mirror)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
find_package(LLAMA.cpp REQUIRED)

# Dependências de sistema
find_package(Threads REQUIRED)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${LLAMA_CPP_INCLUDE_DIRS}
)

# Subdiretórios
add_subdirectory(src/native)
add_subdirectory(src/adapter)
if (BUILD_BINDINGS)
    add_subdirectory(src/bindings)
endif()

if (BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Instalação
install(DIRECTORY include/ DESTINATION include)
install(TARGETS ai-hub-runtime ai-hub-adapter
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(FILES ${CMAKE_BINARY_DIR}/cmake/AIHubRuntimeConfig.cmake
    DESTINATION lib/cmake/ai-hub-runtime
)

# Empacotamento
include(CPack)
set(CPACK_PACKAGE_NAME "ai-hub-runtime")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_GENERATOR "TGZ;ZIP")
```

---

## C API — include/ai-hub/runtime.h

```c
#ifndef AI_HUB_RUNTIME_H
#define AI_HUB_RUNTIME_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

// Version
#define AI_HUB_RUNTIME_VERSION_MAJOR 0
#define AI_HUB_RUNTIME_VERSION_MINOR 1
#define AI_HUB_RUNTIME_VERSION_PATCH 0

// Error codes
typedef enum {
    AI_HUB_OK = 0,
    AI_HUB_ERROR_INVALID_ARGUMENT = -1,
    AI_HUB_ERROR_OUT_OF_MEMORY = -2,
    AI_HUB_ERROR_MODEL_NOT_FOUND = -3,
    AI_HUB_ERROR_MODEL_INVALID = -4,
    AI_HUB_ERROR_LOAD_FAILED = -5,
    AI_HUB_ERROR_INFERENCE_FAILED = -6,
    AI_HUB_ERROR_CONTEXT_FULL = -7,
    AI_HUB_ERROR_NOT_INITIALIZED = -8,
    AI_HUB_ERROR_UNSUPPORTED = -9,
    AI_HUB_ERROR_INTERNAL = -100
} ai_hub_error_t;

// Model types
typedef enum {
    AI_HUB_MODEL_TYPE_GGUF = 0,
    AI_HUB_MODEL_TYPE_SAFETENSORS = 1,
    AI_HUB_MODEL_TYPE_ONNX = 2
} ai_hub_model_type_t;

// Quantization types
typedef enum {
    AI_HUB_QUANT_UNKNOWN = 0,
    AI_HUB_QUANT_Q4_0 = 1,
    AI_HUB_QUANT_Q4_1 = 2,
    AI_HUB_QUANT_Q5_0 = 3,
    AI_HUB_QUANT_Q5_1 = 4,
    AI_HUB_QUANT_Q8_0 = 5,
    AI_HUB_QUANT_Q2_K = 6,
    AI_HUB_QUANT_Q3_K = 7,
    AI_HUB_QUANT_Q4_K = 8,
    AI_HUB_QUANT_Q5_K = 9,
    AI_HUB_QUANT_Q6_K = 10,
    AI_HUB_QUANT_IQ4_NL = 11,
    AI_HUB_QUANT_IQ4_XS = 12
} ai_hub_quant_type_t;

// Opaque handles
typedef struct ai_hub_runtime_t ai_hub_runtime_t;
typedef struct ai_hub_model_t ai_hub_model_t;
typedef struct ai_hub_context_t ai_hub_context_t;
typedef struct ai_hub_inference_params_t ai_hub_inference_params_t;

// Runtime lifecycle
ai_hub_error_t ai_hub_runtime_create(ai_hub_runtime_t** runtime);
ai_hub_error_t ai_hub_runtime_destroy(ai_hub_runtime_t* runtime);
ai_hub_error_t ai_hub_runtime_init(ai_hub_runtime_t* runtime, const char* config_json);

// Model management
ai_hub_error_t ai_hub_model_load(ai_hub_runtime_t* runtime,
                                  const char* model_path,
                                  ai_hub_model_type_t type,
                                  ai_hub_model_t** model);
ai_hub_error_t ai_hub_model_unload(ai_hub_model_t* model);
ai_hub_error_t ai_hub_model_get_info(ai_hub_model_t* model,
                                      char** info_json);

// Context management
ai_hub_error_t ai_hub_context_create(ai_hub_model_t* model,
                                      const ai_hub_inference_params_t* params,
                                      ai_hub_context_t** context);
ai_hub_error_t ai_hub_context_destroy(ai_hub_context_t* context);
ai_hub_error_t ai_hub_context_reset(ai_hub_context_t* context);

// Inference
ai_hub_error_t ai_hub_inference_tokenize(ai_hub_context_t* context,
                                          const char* text,
                                          int32_t** tokens,
                                          size_t* token_count);
ai_hub_error_t ai_hub_inference_detokenize(ai_hub_context_t* context,
                                            const int32_t* tokens,
                                            size_t token_count,
                                            char** text);
ai_hub_error_t ai_hub_inference_generate(ai_hub_context_t* context,
                                          const int32_t* prompt_tokens,
                                          size_t prompt_token_count,
                                          int32_t** output_tokens,
                                          size_t* output_token_count,
                                          ai_hub_inference_callback_t callback,
                                          void* user_data);
ai_hub_error_t ai_hub_inference_embed(ai_hub_context_t* context,
                                       const int32_t* tokens,
                                       size_t token_count,
                                       float** embeddings,
                                       size_t* embedding_count);

// Streaming callback
typedef void (*ai_hub_inference_callback_t)(const char* token, void* user_data, int is_final);

// Inference parameters
struct ai_hub_inference_params_t {
    int32_t n_ctx;           // Context size (0 = model default)
    int32_t n_batch;         // Batch size
    int32_t n_threads;       // Number of threads (0 = auto)
    float temperature;       // Sampling temperature
    float top_p;             // Top-p sampling
    int32_t top_k;           // Top-k sampling
    float repeat_penalty;    // Repeat penalty
    int32_t repeat_last_n;   // Repeat lookback
    int32_t seed;            // Random seed (-1 = random)
    int32_t n_predict;       // Max tokens to generate (-1 = unlimited)
    int32_t n_keep;          // Tokens to keep from prompt (-1 = all)
    int32_t use_mmap;        // Use mmap (1 = yes)
    int32_t use_mlock;       // Use mlock (1 = yes)
    int32_t gpu_layers;      // GPU layers to offload (-1 = all)
};

// Get last error message
const char* ai_hub_get_last_error(void);

// Version string
const char* ai_hub_runtime_version(void);

#ifdef __cplusplus
}
#endif

#endif // AI_HUB_RUNTIME_H
```

---

## Native Runtime Implementation — src/native/runtime.cpp

```cpp
#include "ai-hub/runtime.h"
#include "ai-hub/inference.h"
#include "ai-hub/model.h"
#include "model_loader.hpp"
#include "inference_engine.hpp"
#include "context_manager.hpp"
#include "memory_manager.hpp"
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace ai_hub {

// Internal runtime state
struct RuntimeState {
    bool initialized = false;
    std::string config;
    std::mutex mutex;
    MemoryManager memory_mgr;
    std::unordered_map<void*, std::unique_ptr<Model>> models;
    std::unordered_map<void*, std::unique_ptr<Context>> contexts;
};

static RuntimeState* g_state = nullptr;
static thread_local std::string g_last_error;

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

} // namespace ai_hub

extern "C" {

ai_hub_error_t ai_hub_runtime_create(ai_hub_runtime_t** runtime) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    try {
        auto state = new ai_hub::RuntimeState();
        *runtime = reinterpret_cast<ai_hub_runtime_t*>(state);
        return AI_HUB_OK;
    } catch (const std::bad_alloc&) {
        return AI_HUB_ERROR_OUT_OF_MEMORY;
    }
}

ai_hub_error_t ai_hub_runtime_destroy(ai_hub_runtime_t* runtime) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    // Cleanup models and contexts
    state->models.clear();
    state->contexts.clear();
    delete state;
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_runtime_init(ai_hub_runtime_t* runtime, const char* config_json) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->initialized) return AI_HUB_OK;
    state->config = config_json ? config_json : "{}";
    state->initialized = true;
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_model_load(ai_hub_runtime_t* runtime,
                                  const char* model_path,
                                  ai_hub_model_type_t type,
                                  ai_hub_model_t** model) {
    if (!runtime || !model_path || !model) return AI_HUB_ERROR_INVALID_ARGUMENT;
    if (type != AI_HUB_MODEL_TYPE_GGUF) return AI_HUB_ERROR_UNSUPPORTED;

    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    std::lock_guard<std::mutex> lock(state->mutex);

    try {
        auto loaded_model = ai_hub::load_gguf_model(model_path, state->memory_mgr);
        if (!loaded_model) {
            ai_hub::set_last_error("Failed to load GGUF model: " + std::string(model_path));
            return AI_HUB_ERROR_LOAD_FAILED;
        }
        void* handle = loaded_model.get();
        state->models[handle] = std::move(loaded_model);
        *model = reinterpret_cast<ai_hub_model_t*>(handle);
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Model load exception: ") + e.what());
        return AI_HUB_ERROR_LOAD_FAILED;
    }
}

ai_hub_error_t ai_hub_model_unload(ai_hub_model_t* model) {
    if (!model) return AI_HUB_ERROR_INVALID_ARGUMENT;
    // Note: In practice, need runtime handle to remove from map
    // This is simplified - real impl would need runtime reference
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_model_get_info(ai_hub_model_t* model, char** info_json) {
    if (!model || !info_json) return AI_HUB_ERROR_INVALID_ARGUMENT;
    // Implementation would serialize model metadata to JSON
    *info_json = strdup("{\"model_type\":\"GGUF\",\"status\":\"loaded\"}");
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_context_create(ai_hub_model_t* model,
                                      const ai_hub_inference_params_t* params,
                                      ai_hub_context_t** context) {
    if (!model || !context) return AI_HUB_ERROR_INVALID_ARGUMENT;

    try {
        auto ctx = ai_hub::create_context(model, params);
        *context = reinterpret_cast<ai_hub_context_t*>(ctx.release());
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Context creation failed: ") + e.what());
        return AI_HUB_ERROR_INFERENCE_FAILED;
    }
}

ai_hub_error_t ai_hub_context_destroy(ai_hub_context_t* context) {
    if (!context) return AI_HUB_ERROR_INVALID_ARGUMENT;
    delete reinterpret_cast<ai_hub::Context*>(context);
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_context_reset(ai_hub_context_t* context) {
    if (!context) return AI_HUB_ERROR_INVALID_ARGUMENT;
    reinterpret_cast<ai_hub::Context*>(context)->reset();
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_tokenize(ai_hub_context_t* context,
                                          const char* text,
                                          int32_t** tokens,
                                          size_t* token_count) {
    if (!context || !text || !tokens || !token_count) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    auto result = ctx->tokenize(text);
    *token_count = result.size();
    *tokens = (int32_t*)malloc(result.size() * sizeof(int32_t));
    if (!*tokens) return AI_HUB_ERROR_OUT_OF_MEMORY;
    std::copy(result.begin(), result.end(), *tokens);
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_detokenize(ai_hub_context_t* context,
                                            const int32_t* tokens,
                                            size_t token_count,
                                            char** text) {
    if (!context || !tokens || !text) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    std::string result = ctx->detokenize(tokens, token_count);
    *text = strdup(result.c_str());
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_generate(ai_hub_context_t* context,
                                          const int32_t* prompt_tokens,
                                          size_t prompt_token_count,
                                          int32_t** output_tokens,
                                          size_t* output_token_count,
                                          ai_hub_inference_callback_t callback,
                                          void* user_data) {
    if (!context || !prompt_tokens || !output_tokens || !output_token_count)
        return AI_HUB_ERROR_INVALID_ARGUMENT;

    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    try {
        std::vector<int32_t> output;
        ctx->generate(prompt_tokens, prompt_token_count, output, callback, user_data);
        *output_token_count = output.size();
        *output_tokens = (int32_t*)malloc(output.size() * sizeof(int32_t));
        if (!*output_tokens) return AI_HUB_ERROR_OUT_OF_MEMORY;
        std::copy(output.begin(), output.end(), *output_tokens);
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Generation failed: ") + e.what());
        return AI_HUB_ERROR_INFERENCE_FAILED;
    }
}

ai_hub_error_t ai_hub_inference_embed(ai_hub_context_t* context,
                                       const int32_t* tokens,
                                       size_t token_count,
                                       float** embeddings,
                                       size_t* embedding_count) {
    if (!context || !tokens || !embeddings || !embedding_count)
        return AI_HUB_ERROR_INVALID_ARGUMENT;
    // Implementation for embeddings
    return AI_HUB_ERROR_UNSUPPORTED;
}

const char* ai_hub_get_last_error(void) {
    return ai_hub::g_last_error.c_str();
}

const char* ai_hub_runtime_version(void) {
    return "0.1.0";
}

} // extern "C"
```

---

## Build Scripts — scripts/build.sh

```bash
#!/bin/bash
# Build script for Linux x86_64

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_ROOT}/build/linux-x86_64"

echo "=== AI HUB Runtime Build (Linux x86_64) ==="
echo "Project root: $PROJECT_ROOT"
echo "Build dir: $BUILD_DIR"

# Dependencies check
command -v cmake >/dev/null 2>&1 || { echo "cmake not found"; exit 1; }
command -v make >/dev/null 2>&1 || { echo "make not found"; exit 1; }
command -v g++ >/dev/null 2>&1 || { echo "g++ not found"; exit 1; }

# Clone llama.cpp mirror if not present
LLAMA_CPP_DIR="${PROJECT_ROOT}/third_party/llama.cpp"
if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "Cloning llama.cpp mirror..."
    mkdir -p "$(dirname "$LLAMA_CPP_DIR")"
    git clone https://github.com/alfredo1995/ai-hub-mirror-llama-cpp.git "$LLAMA_CPP_DIR"
fi

# Configure
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$PROJECT_ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_ROOT="$LLAMA_CPP_DIR" \
    -DBUILD_TESTS=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DUSE_CUDA=OFF \
    -DUSE_METAL=OFF \
    -DUSE_VULKAN=OFF \
    -DUSE_OPENCL=OFF

# Build
echo "Building..."
cmake --build . --config Release --parallel $(nproc)

# Run tests
if [ -f "$BUILD_DIR/tests/test_runtime" ]; then
    echo "Running tests..."
    ctest --output-on-failure --parallel $(nproc)
fi

# Generate artifacts
echo "Generating artifacts..."
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts/linux-x86_64"
mkdir -p "$ARTIFACT_DIR"

cp "$BUILD_DIR/lib/libai-hub-runtime.so" "$ARTIFACT_DIR/"
cp "$BUILD_DIR/lib/libai-hub-adapter.so" "$ARTIFACT_DIR/"

# Generate checksums
cd "$ARTIFACT_DIR"
sha256sum * > checksums.sha256
cat checksums.sha256

echo "=== Build Complete ==="
echo "Artifacts in: $ARTIFACT_DIR"
ls -la "$ARTIFACT_DIR"
```

---

## Dependency Manifest — DEPENDENCIES.md

```markdown
# AI HUB Runtime — Dependencies

## Direct Dependencies

| Componente | Versão | Licença | Fonte | SHA-256 | Status |
|------------|--------|---------|-------|---------|--------|
| llama.cpp | mirror @ `7c585224c3f3fda2f355cb543220d1fd8740b200` (tree `5371a8e16a750d21575d0e965e9154d9dca75e7b`, snapshot upstream 2026-12-12, CMake VERSION 1.1.1) | MIT | ai-hub-mirror-llama-cpp (privado) | commit pinned + verified no build | ✅ Usado no gateway (ETAPA 03.3) |
| ggml | (incluso no llama.cpp acima) | MIT | via llama.cpp | — | ✅ |
| SmolLM2-135M-Instruct GGUF Q4_K_M | arquivo `SmolLM2-135M-Instruct-Q4_K_M.gguf` (105454432 bytes) | Apache-2.0 (modelo base SmolLM2; conversão bartowski) | primário: release arquivada em alfredo1995/ai-hub-models `smollm2-135m-q4_k_m-2026-12-13`; fallback público: bartowski/SmolLM2-135M-Instruct-GGUF | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` (verificado nos dois casos; bytes idênticos ao asset arquivado) | ✅ Verificado por SHA-256 |

## Build Dependencies

| Ferramenta | Versão Mínima | Licença |
|------------|---------------|---------|
| CMake | 3.20+ | BSD-3-Clause |
| GCC/Clang | 11+/14+ | GPLv3/Apache-2.0 |
| make/ninja | any | GPLv3/Apache-2.0 |
| Python | 3.8+ (scripts) | PSF |

## System Dependencies (Linux)

| Biblioteca | Pacote (Ubuntu/Debian) | Pacote (Arch) | Pacote (Fedora) |
|------------|------------------------|---------------|-----------------|
| pthread | libc6-dev | glibc | glibc-devel |
| dl | libc6-dev | glibc | glibc-devel |
| m | libc6-dev | glibc | glibc-devel |
| rt | libc6-dev | glibc | glibc-devel |

## Optional GPU Backends

| Backend | Requisito | Status |
|---------|-----------|--------|
| CUDA | CUDA Toolkit 11+ | ⏳ Opcional |
| Metal | macOS 12+ | ⏳ Opcional |
| Vulkan | Vulkan SDK 1.3+ | ⏳ Opcional |
| OpenCL | OpenCL ICD | ⏳ Opcional |
| SYCL | Intel oneAPI | ⏳ Opcional |

## Verificação de Integridade

```bash
# Verificar checksums dos artefatos
cd artifacts/linux-x86_64
sha256sum -c checksums.sha256

# Verificar dependências do runtime
ldd libai-hub-runtime.so | grep "not found"
```

## SBOM (Software Bill of Materials)

Gerado a cada release em formato CycloneDX JSON:

```bash
# Gerar SBOM (requer syft)
syft packages dir:artifacts/linux-x86_64 -o cyclonedx-json > sbom.json
```

---

## Notas de Build

1. **Prioridade**: Linux x86_64 (produção)
2. **Alternativas**: ARM64 (Apple Silicon, Raspberry Pi), WebAssembly (navegador)
3. **Não declarar compatibilidade** antes de testar em cada arquitetura
4. **Arquitetura desejada**: AI HUB Core → Native Adapter → Biblioteca compilada → Modelo GGUF

---

## Gateway de Inferência — proveniência do build (ETAPA 03.3)

- **Fonte do llama.cpp**: espelho próprio `alfredo1995/ai-hub-mirror-llama-cpp`
  no commit pinado `7c585224c3f3fda2f355cb543220d1fd8740b200`, verificado com
  `git rev-parse HEAD` dentro do build (`scripts/clone-llama-cpp.sh`). O espelho
  é uma árvore do upstream `ggml-org/llama.cpp` de 2026-12-12 (CMake VERSION
  1.1.1); sua árvore **não** coincide com as tags `b13101` (2026-12-08,
  tree `a5eacdb6…`) nem `b13171` (2026-12-10, tree `961e89b7…`) — é posterior
  a b13171 e inclui arquivos próprios do espelho (`PROJECT_STATUS.md`).
- **Fallback upstream**: somente com `LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=1`,
  para a tag `b13171` (commit `88405c1afe4557e6e90e078650d94d61a3a568aa`,
  também verificado). Por padrão o fallback está **desligado**.
- **TLS**: verificação de certificados sempre ativa (`http.sslVerify=true`
  explícito); nenhum clone usa `-k`/`sslVerify=false`. O acesso ao espelho
  privado usa header `Authorization: Basic` **somente no comando de fetch**,
  a partir de secret mount do BuildKit (`--mount=type=secret,id=gh_token`) —
  o token nunca entra em URL, camada de imagem ou log.
- **Flags de compilação**: `-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_TOOLS_INSTALL=ON -DLLAMA_USE_PREBUILT_UI=OFF
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON
  -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_INSTALL_LIBDIR=lib
  -DCMAKE_INSTALL_BINDIR=bin` (dispatch por CPUID entre variantes
  x64→sapphirerapids; necessário porque o host de teste é i7-3770/Ivy Bridge
  sem AVX2/FMA — build AVX2 fixo morre com SIGILL nele. `LLAMA_USE_PREBUILT_UI=OFF`
  impede o download não-pinada de assets de UI do Hugging Face no build.)
  Alvo: `linux/amd64`. Stages builder/runtime ambos `ubuntu:24.04`
  (glibc/libstdc++ casados; misturar com Debian bookworm quebra na execução).
- **Modelo**: download por `scripts/download-model.sh` — primeiro o asset da
  release arquivada própria via API do GitHub (token em header), com fallback
  público para o arquivo bartowski do qual o asset foi arquivado. Nos dois
  casos o SHA-256 pinado acima é verificado; divergência é falha dura.
- **Dependências Python do gateway** (`requirements.txt`, corrigido na
  ETAPA 03.3 — os nomes `uvicorns`/`http0x` não existem no PyPI):
  `fastapi==0.110.0`, `uvicorn[standard]==0.29.0`, `pydantic==2.7.0`,
  `httpx==0.27.0` (Python 3.12).
- **Licenças**: llama.cpp/ggml MIT (licença original preservada no espelho);
  SmolLM2 Apache-2.0. O código autoral do AI HUB permanece proprietário.