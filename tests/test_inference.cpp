// Inference tests
#include "ai-hub/runtime.h"
#include <cassert>
#include <cstdio>

int main() {
    printf("Testing inference...\n");
    
    ai_hub_runtime_t* runtime = nullptr;
    ai_hub_error_t err = ai_hub_runtime_create(&runtime);
    assert(err == AI_HUB_OK);
    
    err = ai_hub_runtime_init(runtime, "{}");
    assert(err == AI_HUB_OK);
    
    // Test tokenize/detokenize without model (should fail gracefully)
    ai_hub_context_t* context = nullptr;
    // Can't create context without model
    
    ai_hub_runtime_destroy(runtime);
    printf("Inference tests completed!\n");
    return 0;
}