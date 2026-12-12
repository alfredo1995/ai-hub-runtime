// Memory management tests
#include "ai-hub/runtime.h"
#include "ai-hub/types.h"
#include <cassert>
#include <cstdio>

int main() {
    printf("Testing memory management...\n");
    
    // Test default allocator
    assert(AI_HUB_DEFAULT_ALLOCATOR.alloc != nullptr);
    assert(AI_HUB_DEFAULT_ALLOCATOR.free != nullptr);
    
    void* ptr = AI_HUB_DEFAULT_ALLOCATOR.alloc(1024, AI_HUB_DEFAULT_ALLOCATOR.user_data);
    assert(ptr != nullptr);
    AI_HUB_DEFAULT_ALLOCATOR.free(ptr, AI_HUB_DEFAULT_ALLOCATOR.user_data);
    
    printf("Memory tests passed!\n");
    return 0;
}