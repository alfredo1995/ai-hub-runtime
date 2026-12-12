#include "ai-hub/runtime.h"
#include "ai-hub/inference.h"
#include "ai-hub/model.h"
#include "ai-hub/types.h"
#include "ai-hub/error.h"
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <cstring>
#include <cstdlib>

// Forward declarations for llama.cpp types
extern "C" {
    struct llama_model;
    struct llama_context;
    struct llama_vocab;
}

// Include llama.cpp headers if available
#ifdef LLAMA_CPP_FOUND
#include <llama.h>
#include <ggml.h>
#endif

namespace ai_hub {

// ============================================================================
// Memory Manager
// ============================================================================

class MemoryManager {
public:
    MemoryManager() = default;
    ~MemoryManager() { clear(); }

    void* allocate(size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        void* ptr = std::malloc(size);
        if (!ptr) throw std::bad_alloc();
        allocations_[ptr] = size;
        return ptr;
    }

    void deallocate(void* ptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = allocations_.find(ptr);
        if (it != allocations_.end()) {
            std::free(ptr);
            allocations_.erase(it);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [ptr, size] : allocations_) {
            std::free(ptr);
        }
        allocations_.clear();
    }

    size_t total_allocated() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t total = 0;
        for (const auto& [ptr, size] : allocations_) total += size;
        return total;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<void*, size_t> allocations_;
};

// ============================================================================
// Model Wrapper
// ============================================================================

class Model {
public:
    Model() = default;
    ~Model() { unload(); }

    bool load(const std::string& path, MemoryManager& mem_mgr) {
        path_ = path;
#ifdef LLAMA_CPP_FOUND
        llama_model_params params = llama_model_default_params();
        params.n_gpu_layers = -1; // Offload all to GPU if available
        params.use_mmap = true;
        params.use_mlock = false;
        
        model_ = llama_load_model_from_file(path.c_str(), params);
        if (!model_) return false;
        
        vocab_ = llama_get_vocab(model_);
        return true;
#else
        // Stub for when llama.cpp is not available
        return false;
#endif
    }

    void unload() {
#ifdef LLAMA_CPP_FOUND
        if (model_) {
            llama_free_model(model_);
            model_ = nullptr;
            vocab_ = nullptr;
        }
#endif
    }

    bool is_loaded() const { return model_ != nullptr; }
    const std::string& path() const { return path_; }
    
#ifdef LLAMA_CPP_FOUND
    llama_model* get() const { return model_; }
    const llama_vocab* vocab() const { return vocab_; }
#endif

private:
    std::string path_;
#ifdef LLAMA_CPP_FOUND
    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
#endif
};

// ============================================================================
// Context Wrapper
// ============================================================================

class Context {
public:
    Context() = default;
    ~Context() { destroy(); }

    bool create(Model* model, const ai_hub_inference_params_t* params) {
        model_ = model;
        if (!model_ || !model_->is_loaded()) return false;
        
        if (params) params_ = *params;
        else set_default_params();
        
#ifdef LLAMA_CPP_FOUND
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = params_.n_ctx > 0 ? params_.n_ctx : 2048;
        ctx_params.n_batch = params_.n_batch > 0 ? params_.n_batch : 512;
        ctx_params.n_threads = params_.n_threads > 0 ? params_.n_threads : 0;
        ctx_params.n_threads_batch = params_.n_threads > 0 ? params_.n_threads : 0;
        
        context_ = llama_new_context_with_model(model_->get(), ctx_params);
        if (!context_) return false;
        
        // Initialize sampling parameters
        sampling_params_ = llama_sampling_default_params();
        sampling_params_.temp = params_.temperature > 0 ? params_.temperature : 0.8f;
        sampling_params_.top_p = params_.top_p > 0 ? params_.top_p : 0.95f;
        sampling_params_.top_k = params_.top_k > 0 ? params_.top_k : 40;
        sampling_params_.repeat_penalty = params_.repeat_penalty > 0 ? params_.repeat_penalty : 1.1f;
        sampling_params_.repeat_last_n = params_.repeat_last_n > 0 ? params_.repeat_last_n : 64;
        sampling_params_.seed = params_.seed != 0 ? params_.seed : (uint32_t)time(nullptr);
        
        return true;
#else
        return false;
#endif
    }

    void destroy() {
#ifdef LLAMA_CPP_FOUND
        if (context_) {
            llama_free(context_);
            context_ = nullptr;
        }
#endif
    }

    void reset() {
#ifdef LLAMA_CPP_FOUND
        if (context_) {
            llama_kv_cache_clear(context_);
        }
#endif
    }

    std::vector<int32_t> tokenize(const std::string& text) {
        std::vector<int32_t> tokens;
#ifdef LLAMA_CPP_FOUND
        if (context_ && model_) {
            int n_tokens = -llama_tokenize(model_->vocab(), text.c_str(), text.size(), nullptr, 0, true, false);
            if (n_tokens > 0) {
                tokens.resize(n_tokens);
                llama_tokenize(model_->vocab(), text.c_str(), text.size(), tokens.data(), n_tokens, true, false);
            }
#endif
        return tokens;
    }

    std::string detokenize(const int32_t* tokens, size_t count) {
        std::string result;
#ifdef LLAMA_CPP_FOUND
        if (context_ && model_ && count > 0) {
            for (size_t i = 0; i < count; ++i) {
                const char* piece = llama_token_to_piece(model_->vocab(), tokens[i]);
                if (piece) result += piece;
            }
        }
#endif
        return result;
    }

    void generate(const int32_t* prompt_tokens, size_t prompt_count,
                  std::vector<int32_t>& output,
                  ai_hub_inference_callback_t callback, void* user_data) {
#ifdef LLAMA_CPP_FOUND
        if (!context_ || !model_) return;
        
        int n_predict = params_.n_predict > 0 ? params_.n_predict : -1;
        int n_keep = params_.n_keep >= 0 ? params_.n_keep : (int)prompt_count;
        
        // Feed prompt
        llama_batch batch = llama_batch_get_one(prompt_tokens, prompt_count);
        llama_decode(context_, batch);
        
        // Generate
        int n_generated = 0;
        while (n_predict < 0 || n_generated < n_predict) {
            // Sample next token
            llama_token token = llama_sampling_sample(context_, &sampling_params_, nullptr);
            
            if (llama_token_is_eog(model_->vocab(), token)) break;
            
            output.push_back(token);
            
            // Callback for streaming
            if (callback) {
                const char* piece = llama_token_to_piece(model_->vocab(), token);
                if (piece) callback(piece, user_data, 0);
            }
            
            // Feed back for next iteration
            llama_batch next_batch = llama_batch_get_one(&token, 1);
            llama_decode(context_, next_batch);
            
            n_generated++;
        }
        
        if (callback) callback("", user_data, 1);
#endif
    }

private:
    void set_default_params() {
        params_.n_ctx = 2048;
        params_.n_batch = 512;
        params_.n_threads = 0;
        params_.temperature = 0.8f;
        params_.top_p = 0.95f;
        params_.top_k = 40;
        params_.repeat_penalty = 1.1f;
        params_.repeat_last_n = 64;
        params_.seed = -1;
        params_.n_predict = -1;
        params_.n_keep = -1;
        params_.use_mmap = 1;
        params_.use_mlock = 0;
        params_.gpu_layers = -1;
    }

    Model* model_ = nullptr;
    ai_hub_inference_params_t params_;
    
#ifdef LLAMA_CPP_FOUND
    llama_context* context_ = nullptr;
    llama_sampling_params sampling_params_;
#endif
};

// ============================================================================
// Runtime State
// ============================================================================

struct RuntimeState {
    bool initialized = false;
    std::string config;
    mutable std::mutex mutex;
    MemoryManager memory_mgr;
    std::unordered_map<void*, std::unique_ptr<Model>> models;
    std::unordered_map<void*, std::unique_ptr<Context>> contexts;
};

static RuntimeState* g_state = nullptr;
static thread_local std::string g_last_error;

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

} // namespace ai_hub

// ============================================================================
// C API Implementation
// ============================================================================

extern "C" {

ai_hub_error_t ai_hub_runtime_create(ai_hub_runtime_t** runtime) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    try {
        auto state = new ai_hub::RuntimeState();
        *runtime = reinterpret_cast<ai_hub_runtime_t*>(state);
        return AI_HUB_OK;
    } catch (const std::bad_alloc&) {
        return AI_HUB_ERROR_OUT_OF_MEMORY;
    }
}

ai_hub_error_t ai_hub_runtime_destroy(ai_hub_runtime_t* runtime) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    state->models.clear();
    state->contexts.clear();
    delete state;
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_runtime_init(ai_hub_runtime_t* runtime, const char* config_json) {
    if (!runtime) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->initialized) return AI_HUB_OK;
    state->config = config_json ? config_json : "{}";
    state->initialized = true;
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_model_load(ai_hub_runtime_t* runtime,
                                  const char* model_path,
                                  ai_hub_model_type_t type,
                                  ai_hub_model_t** model) {
    if (!runtime || !model_path || !model) return AI_HUB_ERROR_INVALID_ARGUMENT;
    if (type != AI_HUB_MODEL_TYPE_GGUF) return AI_HUB_ERROR_UNSUPPORTED;

    auto state = reinterpret_cast<ai_hub::RuntimeState*>(runtime);
    std::lock_guard<std::mutex> lock(state->mutex);

    try {
        auto loaded_model = std::make_unique<ai_hub::Model>();
        if (!loaded_model->load(model_path, state->memory_mgr)) {
            ai_hub::set_last_error("Failed to load GGUF model: " + std::string(model_path));
            return AI_HUB_ERROR_LOAD_FAILED;
        }
        void* handle = loaded_model.get();
        state->models[handle] = std::move(loaded_model);
        *model = reinterpret_cast<ai_hub_model_t*>(handle);
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Model load exception: ") + e.what());
        return AI_HUB_ERROR_LOAD_FAILED;
    }
}

ai_hub_error_t ai_hub_model_unload(ai_hub_model_t* model) {
    if (!model) return AI_HUB_ERROR_INVALID_ARGUMENT;
    // Note: Would need runtime reference to remove from map
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_model_get_info(ai_hub_model_t* model, char** info_json) {
    if (!model || !info_json) return AI_HUB_ERROR_INVALID_ARGUMENT;
    *info_json = strdup("{\"model_type\":\"GGUF\",\"status\":\"loaded\"}");
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_context_create(ai_hub_model_t* model,
                                      const ai_hub_inference_params_t* params,
                                      ai_hub_context_t** context) {
    if (!model || !context) return AI_HUB_ERROR_INVALID_ARGUMENT;

    try {
        auto ctx = std::make_unique<ai_hub::Context>();
        if (!ctx->create(reinterpret_cast<ai_hub::Model*>(model), params)) {
            ai_hub::set_last_error("Failed to create context");
            return AI_HUB_ERROR_INFERENCE_FAILED;
        }
        *context = reinterpret_cast<ai_hub_context_t*>(ctx.release());
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Context creation failed: ") + e.what());
        return AI_HUB_ERROR_INFERENCE_FAILED;
    }
}

ai_hub_error_t ai_hub_context_destroy(ai_hub_context_t* context) {
    if (!context) return AI_HUB_ERROR_INVALID_ARGUMENT;
    delete reinterpret_cast<ai_hub::Context*>(context);
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_context_reset(ai_hub_context_t* context) {
    if (!context) return AI_HUB_ERROR_INVALID_ARGUMENT;
    reinterpret_cast<ai_hub::Context*>(context)->reset();
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_tokenize(ai_hub_context_t* context,
                                          const char* text,
                                          int32_t** tokens,
                                          size_t* token_count) {
    if (!context || !text || !tokens || !token_count) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    auto result = ctx->tokenize(text);
    *token_count = result.size();
    *tokens = (int32_t*)std::malloc(result.size() * sizeof(int32_t));
    if (!*tokens) return AI_HUB_ERROR_OUT_OF_MEMORY;
    std::copy(result.begin(), result.end(), *tokens);
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_detokenize(ai_hub_context_t* context,
                                            const int32_t* tokens,
                                            size_t token_count,
                                            char** text) {
    if (!context || !tokens || !text) return AI_HUB_ERROR_INVALID_ARGUMENT;
    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    std::string result = ctx->detokenize(tokens, token_count);
    *text = strdup(result.c_str());
    return AI_HUB_OK;
}

ai_hub_error_t ai_hub_inference_generate(ai_hub_context_t* context,
                                          const int32_t* prompt_tokens,
                                          size_t prompt_token_count,
                                          int32_t** output_tokens,
                                          size_t* output_token_count,
                                          ai_hub_inference_callback_t callback,
                                          void* user_data) {
    if (!context || !prompt_tokens || !output_tokens || !output_token_count)
        return AI_HUB_ERROR_INVALID_ARGUMENT;

    auto ctx = reinterpret_cast<ai_hub::Context*>(context);
    try {
        std::vector<int32_t> output;
        ctx->generate(prompt_tokens, prompt_token_count, output, callback, user_data);
        *output_token_count = output.size();
        *output_tokens = (int32_t*)std::malloc(output.size() * sizeof(int32_t));
        if (!*output_tokens) return AI_HUB_ERROR_OUT_OF_MEMORY;
        std::copy(output.begin(), output.end(), *output_tokens);
        return AI_HUB_OK;
    } catch (const std::exception& e) {
        ai_hub::set_last_error(std::string("Generation failed: ") + e.what());
        return AI_HUB_ERROR_INFERENCE_FAILED;
    }
}

ai_hub_error_t ai_hub_inference_embed(ai_hub_context_t* context,
                                       const int32_t* tokens,
                                       size_t token_count,
                                       float** embeddings,
                                       size_t* embedding_count) {
    return AI_HUB_ERROR_UNSUPPORTED;
}

const char* ai_hub_get_last_error(void) {
    return ai_hub::g_last_error.c_str();
}

const char* ai_hub_runtime_version(void) {
    return "0.1.0";
}

} // extern "C"