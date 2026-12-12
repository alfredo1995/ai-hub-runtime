cmake_minimum_required(VERSION 3.20)
project(ai-hub-runtime
    VERSION 0.1.0
    LANGUAGES C CXX
    DESCRIPTION "AI HUB Native Runtime for GGUF Inference"
)

# Políticas modernas do CMake
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Configurações de build
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug/Release/RelWithDebInfo/MinSizeRel)")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Opções
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BUILD_STATIC_LIBS "Build static libraries" OFF)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_BINDINGS "Build language bindings" OFF)
option(USE_CUDA "Enable CUDA support" OFF)
option(USE_METAL "Enable Metal support" OFF)
option(USE_VULKAN "Enable Vulkan support" OFF)
option(USE_OPENCL "Enable OpenCL support" OFF)

# Diretórios de saída
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Módulos CMake personalizados
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Encontrar llama.cpp (do nosso mirror)
# Permite override via LLAMA_CPP_ROOT
if (DEFINED ENV{LLAMA_CPP_ROOT})
    set(LLAMA_CPP_ROOT $ENV{LLAMA_CPP_ROOT})
endif()

find_path(LLAMA_CPP_INCLUDE_DIR
    NAMES ggml.h llama.h
    PATHS ${LLAMA_CPP_ROOT} ${LLAMA_CPP_ROOT}/include
    PATH_SUFFIXES ""
    NO_DEFAULT_PATH
)

find_library(LLAMA_CPP_LIBRARY
    NAMES llama ggml
    PATHS ${LLAMA_CPP_ROOT} ${LLAMA_CPP_ROOT}/build ${LLAMA_CPP_ROOT}/build/bin
    NO_DEFAULT_PATH
)

if (LLAMA_CPP_INCLUDE_DIR AND LLAMA_CPP_LIBRARY)
    set(LLAMA_CPP_FOUND TRUE)
    message(STATUS "Found llama.cpp: ${LLAMA_CPP_INCLUDE_DIR}")
else()
    message(WARNING "llama.cpp not found at ${LLAMA_CPP_ROOT}. Building without llama.cpp integration.")
    set(LLAMA_CPP_FOUND FALSE)
endif()

# Dependências de sistema
find_package(Threads REQUIRED)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${LLAMA_CPP_INCLUDE_DIR}
)

# Subdiretórios
add_subdirectory(src/native)
add_subdirectory(src/adapter)
if (BUILD_BINDINGS)
    add_subdirectory(src/bindings)
endif()

if (BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Configuração de instalação
include(GNUInstallDirs)

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS ai-hub-runtime ai-hub-adapter
    EXPORT ai-hub-runtime-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT ai-hub-runtime-targets
    FILE AIHubRuntimeTargets.cmake
    NAMESPACE ai-hub::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ai-hub-runtime
)

# Gerar arquivo de configuração para find_package
configure_file(
    ${CMAKE_SOURCE_DIR}/cmake/AIHubRuntimeConfig.cmake.in
    ${CMAKE_BINARY_DIR}/AIHubRuntimeConfig.cmake
    @ONLY
)

install(FILES ${CMAKE_BINARY_DIR}/AIHubRuntimeConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ai-hub-runtime
)

# Empacotamento
include(CPack)
set(CPACK_PACKAGE_NAME "ai-hub-runtime")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "AI HUB Native Runtime for GGUF Inference")
set(CPACK_PACKAGE_VENDOR "AI HUB")
set(CPACK_GENERATOR "TGZ;ZIP")
set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")