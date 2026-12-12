# Adapter library - C++ to C API bridge

set(ADAPTER_SOURCES
    native_adapter.cpp
    inference_adapter.cpp
)

add_library(ai-hub-adapter ${ADAPTER_SOURCES})

target_include_directories(ai-hub-adapter
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ai-hub-adapter
    PUBLIC ai-hub-runtime
)

set_target_properties(ai-hub-adapter PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${AI_HUB_RUNTIME_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)