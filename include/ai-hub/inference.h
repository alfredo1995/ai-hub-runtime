#ifndef AI_HUB_INFERENCE_H
#define AI_HUB_INFERENCE_H

#ifdef __cplusplus
extern "C" {
#endif

#include "runtime.h"

// Extended inference parameters for advanced use
typedef struct {
    ai_hub_inference_params_t base;
    
    // Advanced sampling
    float min_p;              // Min-p sampling (0 = disabled)
    float tfs_z;              // Tail-free sampling (0 = disabled)
    float typical_p;          // Typical sampling (0 = disabled)
    int32_t mirostat;         // Mirostat sampling (0 = disabled, 1 = v1, 2 = v2)
    float mirostat_tau;       // Mirostat tau
    float mirostat_eta;       // Mirostat eta
    
    // Grammar/constrained generation
    const char* grammar;      // GBNF grammar string
    const char* json_schema;  // JSON schema for structured output
    
    // Logits processing
    int32_t* logit_bias;      // Array of (token_id, bias) pairs
    size_t logit_bias_count;
    
    // Stop sequences
    const char** stop_sequences;
    size_t stop_sequence_count;
    
    // Presence/frequency penalties
    float presence_penalty;
    float frequency_penalty;
    
    // Streaming
    int32_t stream;           // Enable streaming (1 = yes)
    
} ai_hub_inference_params_ext_t;

// Batch inference
typedef struct {
    const int32_t* tokens;
    size_t token_count;
    int32_t* output_tokens;
    size_t* output_token_count;
    void* user_data;
} ai_hub_batch_item_t;

ai_hub_error_t ai_hub_inference_batch(ai_hub_context_t* context,
                                       ai_hub_batch_item_t* items,
                                       size_t item_count,
                                       ai_hub_inference_params_ext_t* params);

// Tool calling support
typedef struct {
    const char* name;
    const char* arguments_json;
} ai_hub_tool_call_t;

typedef void (*ai_hub_tool_callback_t)(const ai_hub_tool_call_t* tool_call, void* user_data);

ai_hub_error_t ai_hub_inference_generate_with_tools(ai_hub_context_t* context,
                                                     const int32_t* prompt_tokens,
                                                     size_t prompt_token_count,
                                                     const char* tools_json,
                                                     ai_hub_tool_callback_t tool_callback,
                                                     void* user_data);

// Metrics
typedef struct {
    double prompt_eval_time_ms;
    double eval_time_ms;
    int32_t prompt_tokens;
    int32_t eval_tokens;
    float tokens_per_second;
} ai_hub_metrics_t;

ai_hub_error_t ai_hub_context_get_metrics(ai_hub_context_t* context, ai_hub_metrics_t* metrics);

#ifdef __cplusplus
}
#endif

#endif // AI_HUB_INFERENCE_H