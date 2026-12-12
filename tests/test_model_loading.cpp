// Model loading tests
#include "ai-hub/runtime.h"
#include <cassert>
#include <cstdio>

int main() {
    printf("Testing model loading...\n");
    
    ai_hub_runtime_t* runtime = nullptr;
    ai_hub_error_t err = ai_hub_runtime_create(&runtime);
    assert(err == AI_HUB_OK);
    
    err = ai_hub_runtime_init(runtime, "{}");
    assert(err == AI_HUB_OK);
    
    // Test loading non-existent model (should fail gracefully)
    ai_hub_model_t* model = nullptr;
    err = ai_hub_model_load(runtime, "/nonexistent/model.gguf", AI_HUB_MODEL_TYPE_GGUF, &model);
    // Expected to fail since model doesn't exist
    printf("Load non-existent model: %s (expected)\n", err == AI_HUB_ERROR_LOAD_FAILED ? "FAILED as expected" : "UNEXPECTED");
    
    ai_hub_runtime_destroy(runtime);
    printf("Model loading tests completed!\n");
    return 0;
}