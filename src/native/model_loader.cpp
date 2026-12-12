// Stub implementations for when llama.cpp is not linked
// These will be replaced by the actual implementation in runtime.cpp

#include "ai-hub/runtime.h"
#include "ai-hub/model.h"
#include <cstring>

namespace ai_hub {

Model* load_gguf_model(const char* path, MemoryManager& mem_mgr) {
    // This is a stub - real implementation in runtime.cpp
    return nullptr;
}

Context* create_context(Model* model, const ai_hub_inference_params_t* params) {
    // This is a stub - real implementation in runtime.cpp
    return nullptr;
}

} // namespace ai_hub