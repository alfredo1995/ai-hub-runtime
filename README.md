# AI HUB Runtime

> **Runtime nativo para inferência de modelos GGUF via llama.cpp**

## Visão Geral

O AI HUB Runtime é a camada computacional do AI HUB, fornecendo inferência nativa de modelos GGUF através de uma biblioteca C/C++ de alto desempenho baseada no llama.cpp.

### Arquitetura

```
AI HUB Core ? Native Adapter ? libai-hub-runtime.so ? Modelo GGUF
```

### Características

- **C API estável** para integração com qualquer linguagem
- **Inferência streaming** com callbacks token-a-token
- **Suporte a quantização** (Q4_K, Q5_K, Q8_0, IQ4, etc.)
- **Offloading GPU** (CUDA, Metal, Vulkan, OpenCL, SYCL)
- **Gerenciamento de memória** com allocators personalizáveis
- **Métricas de performance** (tokens/s, latência, uso de memória)
- **Tool calling** nativo
- **Structured output** (JSON schema, grammars)

## Build

### Pré-requisitos

- Linux x86_64 (produção), ARM64, WebAssembly (experimental)
- CMake 3.20+
- GCC 11+ ou Clang 14+
- llama.cpp (via nosso mirror: `ai-hub-mirror-llama-cpp`)

### Build Rápido

```bash
# Clone com submódulos
git clone --recurse-submodules https://github.com/alfredo1995/ai-hub-runtime.git
cd ai-hub-runtime

# Build automatizado
./scripts/build.sh

# Artefatos em artifacts/linux-x86_64/
```

### Build Manual

```bash
# 1. Build llama.cpp
cd third_party/llama.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --parallel

# 2. Build ai-hub-runtime
cd ../../..
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT=../third_party/llama.cpp
cmake --build . --parallel
```

## API

### C API (Estável)

```c
#include <ai-hub/runtime.h>

// Criar runtime
ai_hub_runtime_t* runtime;
ai_hub_runtime_create(&runtime);
ai_hub_runtime_init(runtime, "{}");

// Carregar modelo
ai_hub_model_t* model;
ai_hub_model_load(runtime, "model.gguf", AI_HUB_MODEL_TYPE_GGUF, &model);

// Criar contexto
ai_hub_inference_params_t params = {
    .temperature = 0.8f,
    .top_p = 0.95f,
    .n_predict = 512
};
ai_hub_context_t* ctx;
ai_hub_context_create(model, &params, &ctx);

// Inferência streaming
ai_hub_inference_generate(ctx, prompt_tokens, prompt_count,
    &output_tokens, &output_count,
    [](const char* token, void* user_data, int is_final) {
        printf("%s", token);
        fflush(stdout);
    },
    NULL);

// Cleanup
ai_hub_context_destroy(ctx);
ai_hub_model_unload(model);
ai_hub_runtime_destroy(runtime);
```

### InferenceEngine Contract (TypeScript)

O runtime implementa o contrato `InferenceEngine` do `packages/contracts`:

```typescript
interface InferenceEngine {
  complete(request: CompleteRequest): Promise<CompleteResponse>;
  stream(request: StreamRequest): AsyncIterable<StreamChunk>;
  embed(request: EmbedRequest): Promise<EmbedResponse>;
  cancel(requestId: string): Promise<void>;
}
```

## Estrutura do Projeto

```
ai-hub-runtime/
??? CMakeLists.txt
??? cmake/
?   ??? FindLLAMA.cpp.cmake
?   ??? AIHubRuntimeConfig.cmake.in
??? include/ai-hub/
?   ??? runtime.h      # C API principal
?   ??? inference.h    # Parâmetros avançados
?   ??? model.h        # Metadados de modelo
?   ??? types.h        # Tipos base
?   ??? error.h        # Tratamento de erros
??? src/
?   ??? native/        # Implementação C++ core
?   ?   ??? runtime.cpp
?   ?   ??? model_loader.cpp
?   ?   ??? inference_engine.cpp
?   ?   ??? context_manager.cpp
?   ?   ??? memory_manager.cpp
?   ??? adapter/       # Adapters para contratos
?       ??? native_adapter.cpp
?       ??? inference_adapter.cpp
??? tests/
??? scripts/
?   ??? build.sh
?   ??? test.sh
?   ??? package.sh
?   ??? checksum.sh
??? artifacts/         # Build outputs (gitignored)
??? DEPENDENCIES.md
??? README.md
```

## Dependências

Ver [DEPENDENCIES.md](DEPENDENCIES.md) para lista completa.

| Componente | Versão | Licença | Fonte |
|------------|--------|---------|-------|
| llama.cpp | b4320 | MIT | ai-hub-mirror-llama-cpp |
| ggml | master | MIT | ai-hub-mirror-ggml |

## Testes

```bash
./scripts/test.sh
```

## Empacotamento

```bash
./scripts/package.sh
# Gera .tar.gz e .zip em packages/
```

## Checksums

```bash
./scripts/checksum.sh
# Gera checksums.sha256 e checksums.sha512
```

## Licença

Código original: **Proprietária** — Todos os direitos reservados (Alfredo Gomes Pereira de Oliveira, 2026).

Componentes de terceiros (llama.cpp, ggml): Mantêm suas licenças originais (MIT).

Ver [LICENSE](../LICENSE) e [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Status

Ver [PROJECT_STATUS.md](PROJECT_STATUS.md) para progresso atual.

---

**AI HUB Runtime v0.1.0** — Camada computacional nativa para o AI HUB