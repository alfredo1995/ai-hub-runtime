#!/bin/bash
# Download and verify model from AI HUB Models release
# Usage: ./scripts/download_model.sh [model_name]

set -euo pipefail

MODEL_NAME="${1:-smollm2-135m-q4_k_m}"
RELEASE_TAG="smollm2-135m-q4_k_m-2026-12-13"
REPO="alfredo1995/ai-hub-models"
MODEL_DIR="models"

EXPECTED_SHA256="TODO: Add actual SHA256 from release"
EXPECTED_SIZE=105454432

mkdir -p "$MODEL_DIR"

MODEL_FILE="${MODEL_NAME}.gguf"
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
DOWNLOAD_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}/${MODEL_FILE}"

echo "=== AI HUB Model Download ==="
echo "Model: $MODEL_NAME"
echo "Release: $RELEASE_TAG"
echo "URL: $DOWNLOAD_URL"
echo "Output: $MODEL_PATH"

# Download with progress
if command -v wget >/dev/null 2>&1; then
    wget --progress=bar:force -O "$MODEL_PATH" "$DOWNLOAD_URL"
elif command -v curl >/dev/null 2>&1; then
    curl -L --progress-bar -o "$MODEL_PATH" "$DOWNLOAD_URL"
else
    echo "ERROR: Neither wget nor curl found"
    exit 1
fi

# Verify file size
ACTUAL_SIZE=$(stat -c%s "$MODEL_PATH" 2>/dev/null || stat -f%z "$MODEL_PATH" 2>/dev/null)
if [ "$ACTUAL_SIZE" -ne "$EXPECTED_SIZE" ]; then
    echo "WARNING: File size mismatch!"
    echo "Expected: $EXPECTED_SIZE"
    echo "Actual: $ACTUAL_SIZE"
fi

# Verify SHA256
if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(sha256sum "$MODEL_PATH" | cut -d' ' -f1)
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(shasum -a 256 "$MODEL_PATH" | cut -d' ' -f1)
else
    echo "WARNING: No SHA256 tool available"
    exit 0
fi

echo "SHA256: $ACTUAL_SHA256"

if [ "$EXPECTED_SHA256" != "TODO: Add actual SHA256 from release" ]; then
    if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
        echo "ERROR: SHA256 mismatch!"
        echo "Expected: $EXPECTED_SHA256"
        echo "Actual: $ACTUAL_SHA256"
        exit 1
    fi
    echo "SHA256 verified successfully"
else
    echo "WARNING: Expected SHA256 not set - skipping verification"
    echo "Please update EXPECTED_SHA256 in this script"
fi

echo "=== Download Complete ==="
echo "Model ready at: $MODEL_PATH"