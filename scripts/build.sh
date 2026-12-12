#!/bin/bash
# Build script for Linux x86_64

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_ROOT}/build/linux-x86_64"

echo "=== AI HUB Runtime Build (Linux x86_64) ==="
echo "Project root: $PROJECT_ROOT"
echo "Build dir: $BUILD_DIR"

# Check dependencies
command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake not found"; exit 1; }
command -v make >/dev/null 2>&1 || { echo "ERROR: make not found"; exit 1; }
command -v g++ >/dev/null 2>&1 || { echo "ERROR: g++ not found"; exit 1; }

# Clone llama.cpp mirror if not present
LLAMA_CPP_DIR="${PROJECT_ROOT}/third_party/llama.cpp"
if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "Cloning llama.cpp mirror..."
    mkdir -p "$(dirname "$LLAMA_CPP_DIR")"
    git clone https://github.com/alfredo1995/ai-hub-mirror-llama-cpp.git "$LLAMA_CPP_DIR"
fi

# Build llama.cpp first
echo "Building llama.cpp..."
cd "$LLAMA_CPP_DIR"
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build . --config Release --parallel $(nproc)

# Configure ai-hub-runtime
echo "Configuring ai-hub-runtime..."
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$PROJECT_ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_ROOT="$LLAMA_CPP_DIR" \
    -DBUILD_TESTS=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DUSE_CUDA=OFF \
    -DUSE_METAL=OFF \
    -DUSE_VULKAN=OFF \
    -DUSE_OPENCL=OFF

# Build
echo "Building ai-hub-runtime..."
cmake --build . --config Release --parallel $(nproc)

# Run tests
if [ -f "$BUILD_DIR/tests/test_runtime" ]; then
    echo "Running tests..."
    ctest --output-on-failure --parallel $(nproc)
fi

# Generate artifacts
echo "Generating artifacts..."
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts/linux-x86_64"
mkdir -p "$ARTIFACT_DIR"

cp "$BUILD_DIR/lib/libai-hub-runtime.so" "$ARTIFACT_DIR/" 2>/dev/null || true
cp "$BUILD_DIR/lib/libai-hub-adapter.so" "$ARTIFACT_DIR/" 2>/dev/null || true

# Generate checksums
cd "$ARTIFACT_DIR"
sha256sum * > checksums.sha256 2>/dev/null || true
cat checksums.sha256 2>/dev/null || true

echo "=== Build Complete ==="
echo "Artifacts in: $ARTIFACT_DIR"
ls -la "$ARTIFACT_DIR" 2>/dev/null || true