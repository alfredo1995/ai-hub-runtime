#!/bin/bash
# Package artifacts for distribution

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts/linux-x86_64"
PACKAGE_DIR="${PROJECT_ROOT}/packages"

echo "=== Packaging AI HUB Runtime ==="

mkdir -p "$PACKAGE_DIR"

VERSION=$(grep -oP 'VERSION \K[0-9.]+' "$PROJECT_ROOT/CMakeLists.txt" | head -1)
PACKAGE_NAME="ai-hub-runtime-${VERSION}-linux-x86_64"

cd "$ARTIFACT_DIR"
tar -czf "${PACKAGE_DIR}/${PACKAGE_NAME}.tar.gz" .
zip -r "${PACKAGE_DIR}/${PACKAGE_NAME}.zip" .

echo "Packages created in: $PACKAGE_DIR"
ls -la "$PACKAGE_DIR"