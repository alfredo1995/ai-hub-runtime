#ifndef AI_HUB_ERROR_H
#define AI_HUB_ERROR_H

#ifdef __cplusplus
extern "C" {
#endif

#include "runtime.h"

// Error domain for categorization
typedef enum {
    AI_HUB_ERROR_DOMAIN_RUNTIME = 0,
    AI_HUB_ERROR_DOMAIN_MODEL = 1,
    AI_HUB_ERROR_DOMAIN_INFERENCE = 2,
    AI_HUB_ERROR_DOMAIN_CONTEXT = 3,
    AI_HUB_ERROR_DOMAIN_MEMORY = 4,
    AI_HUB_ERROR_DOMAIN_IO = 5,
    AI_HUB_ERROR_DOMAIN_VALIDATION = 6,
} ai_hub_error_domain_t;

// Detailed error info
typedef struct {
    ai_hub_error_t code;
    ai_hub_error_domain_t domain;
    const char* message;
    const char* file;
    int line;
    const char* function;
} ai_hub_error_info_t;

// Get detailed error info (thread-local)
ai_hub_error_t ai_hub_get_error_info(ai_hub_error_info_t* info);

// Set error info (for internal use)
void ai_hub_set_error(ai_hub_error_t code, ai_hub_error_domain_t domain, const char* fmt, ...);

// Format error message
const char* ai_hub_error_string(ai_hub_error_t code);
const char* ai_hub_error_domain_string(ai_hub_error_domain_t domain);

// Result type for functions that can fail
typedef struct {
    ai_hub_error_t error;
    void* value;
} ai_hub_result_t;

#define AI_HUB_RESULT_OK(val) (ai_hub_result_t){AI_HUB_OK, (val)}
#define AI_HUB_RESULT_ERR(code) (ai_hub_result_t){(code), NULL}

#ifdef __cplusplus
}
#endif

#endif // AI_HUB_ERROR_H