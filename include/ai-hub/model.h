#ifndef AI_HUB_MODEL_H
#define AI_HUB_MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include "runtime.h"

// Model metadata
typedef struct {
    const char* name;
    const char* version;
    const char* author;
    const char* description;
    const char* license;
    const char* architecture;
    int32_t n_params;
    int32_t n_layers;
    int32_t n_embd;
    int32_t n_head;
    int32_t n_kv_head;
    int32_t vocab_size;
    int32_t max_context;
    ai_hub_quant_type_t quantization;
    const char* file_path;
    uint64_t file_size;
    char sha256[65];
} ai_hub_model_metadata_t;

ai_hub_error_t ai_hub_model_get_metadata(ai_hub_model_t* model, ai_hub_model_metadata_t* metadata);

// Model validation
ai_hub_error_t ai_hub_model_verify(ai_hub_model_t* model, int32_t* is_valid);
ai_hub_error_t ai_hub_model_verify_checksum(const char* model_path, const char* expected_sha256, int32_t* matches);

// Model info as JSON (for backward compatibility)
ai_hub_error_t ai_hub_model_get_info_json(ai_hub_model_t* model, char** info_json);

// Model unload with reference counting
ai_hub_error_t ai_hub_model_retain(ai_hub_model_t* model);
ai_hub_error_t ai_hub_model_release(ai_hub_model_t* model);

#ifdef __cplusplus
}
#endif

#endif // AI_HUB_MODEL_H