#!/bin/bash
# Test runner script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_ROOT}/build/linux-x86_64"

echo "=== Running AI HUB Runtime Tests ==="

if [ ! -d "$BUILD_DIR" ]; then
    echo "Build directory not found. Run build.sh first."
    exit 1
fi

cd "$BUILD_DIR"
ctest --output-on-failure --parallel $(nproc)

echo "=== Tests Complete ==="