// Runtime basic tests
#include "ai-hub/runtime.h"
#include <cassert>
#include <cstdio>

int main() {
    printf("Testing AI HUB Runtime...\n");
    
    // Test version
    const char* version = ai_hub_runtime_version();
    printf("Version: %s\n", version);
    assert(version != nullptr);
    
    // Test runtime create/destroy
    ai_hub_runtime_t* runtime = nullptr;
    ai_hub_error_t err = ai_hub_runtime_create(&runtime);
    assert(err == AI_HUB_OK);
    assert(runtime != nullptr);
    
    err = ai_hub_runtime_init(runtime, "{}");
    assert(err == AI_HUB_OK);
    
    ai_hub_runtime_destroy(runtime);
    printf("Runtime create/destroy: OK\n");
    
    // Test error handling
    const char* err_msg = ai_hub_get_last_error();
    printf("Error message: %s\n", err_msg ? err_msg : "(none)");
    
    printf("All runtime tests passed!\n");
    return 0;
}