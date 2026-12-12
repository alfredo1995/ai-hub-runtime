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