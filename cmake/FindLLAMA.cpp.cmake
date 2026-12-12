# Find module for llama.cpp
# Sets:
#   LLAMA_CPP_FOUND - true if found
#   LLAMA_CPP_INCLUDE_DIRS - include directories
#   LLAMA_CPP_LIBRARIES - libraries to link
#   LLAMA_CPP_VERSION - version string

if (LLAMA_CPP_FOUND)
    return()
endif()

# Allow user to specify root directory
if (DEFINED ENV{LLAMA_CPP_ROOT})
    set(LLAMA_CPP_ROOT $ENV{LLAMA_CPP_ROOT})
endif()

# Search paths
set(LLAMA_CPP_SEARCH_PATHS
    ${LLAMA_CPP_ROOT}
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp
    ${CMAKE_SOURCE_DIR}/../ai-hub-mirror-llama-cpp
    /usr/local
    /opt/llama.cpp
)

find_path(LLAMA_CPP_INCLUDE_DIR
    NAMES ggml.h llama.h
    PATHS ${LLAMA_CPP_SEARCH_PATHS}
    PATH_SUFFIXES include
)

find_library(LLAMA_CPP_LIBRARY_llama
    NAMES llama
    PATHS ${LLAMA_CPP_SEARCH_PATHS}
    PATH_SUFFIXES build build/bin lib
)

find_library(LLAMA_CPP_LIBRARY_ggml
    NAMES ggml
    PATHS ${LLAMA_CPP_SEARCH_PATHS}
    PATH_SUFFIXES build build/bin lib
)

# Handle QUIETLY and REQUIRED arguments
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(LLAMA_CPP
    REQUIRED_VARS LLAMA_CPP_INCLUDE_DIR LLAMA_CPP_LIBRARY_llama LLAMA_CPP_LIBRARY_ggml
    VERSION_VAR LLAMA_CPP_VERSION
)

if (LLAMA_CPP_FOUND)
    set(LLAMA_CPP_INCLUDE_DIRS ${LLAMA_CPP_INCLUDE_DIR})
    set(LLAMA_CPP_LIBRARIES ${LLAMA_CPP_LIBRARY_llama} ${LLAMA_CPP_LIBRARY_ggml})
    set(LLAMA_CPP_DEFINITIONS "")
    message(STATUS "Found llama.cpp: ${LLAMA_CPP_INCLUDE_DIR}")
    message(STATUS "  Libraries: ${LLAMA_CPP_LIBRARIES}")
endif()

mark_as_advanced(LLAMA_CPP_INCLUDE_DIR LLAMA_CPP_LIBRARY_llama LLAMA_CPP_LIBRARY_ggml)