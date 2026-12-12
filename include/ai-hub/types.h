#ifndef AI_HUB_TYPES_H
#define AI_HUB_TYPES_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

// Basic types
typedef int8_t ai_hub_i8;
typedef int16_t ai_hub_i16;
typedef int32_t ai_hub_i32;
typedef int64_t ai_hub_i64;
typedef uint8_t ai_hub_u8;
typedef uint16_t ai_hub_u16;
typedef uint32_t ai_hub_u32;
typedef uint64_t ai_hub_u64;
typedef float ai_hub_f32;
typedef double ai_hub_f64;
typedef int32_t ai_hub_bool;

// String view (non-owning)
typedef struct {
    const char* data;
    size_t len;
} ai_hub_string_view_t;

// Array view (non-owning)
typedef struct {
    void* data;
    size_t count;
    size_t stride;
} ai_hub_array_view_t;

// Tensor descriptor (for embeddings, logits, etc.)
typedef struct {
    ai_hub_f32* data;
    int64_t* shape;
    size_t ndim;
    size_t dtype; // 0 = f32, 1 = f16, 2 = i32, etc.
} ai_hub_tensor_t;

// Memory allocation callbacks
typedef void* (*ai_hub_alloc_fn_t)(size_t size, void* user_data);
typedef void (*ai_hub_free_fn_t)(void* ptr, void* user_data);

typedef struct {
    ai_hub_alloc_fn_t alloc;
    ai_hub_free_fn_t free;
    void* user_data;
} ai_hub_allocator_t;

// Default allocator (malloc/free)
extern const ai_hub_allocator_t AI_HUB_DEFAULT_ALLOCATOR;

// Initialize with custom allocator
void ai_hub_set_global_allocator(const ai_hub_allocator_t* allocator);

#ifdef __cplusplus
}
#endif

#endif // AI_HUB_TYPES_H