# Native runtime library

set(NATIVE_SOURCES
    runtime.cpp
    model_loader.cpp
    inference_engine.cpp
    context_manager.cpp
    memory_manager.cpp
)

add_library(ai-hub-runtime ${NATIVE_SOURCES})

target_include_directories(ai-hub-runtime
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai-hub-runtime
    PUBLIC ${LLAMA_CPP_LIBRARIES} Threads::Threads
)

target_compile_definitions(ai-hub-runtime
    PRIVATE AI_HUB_RUNTIME_BUILD
)

set_target_properties(ai-hub-runtime PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${AI_HUB_RUNTIME_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)