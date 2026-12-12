#!/bin/bash
# Generate and verify checksums

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts/linux-x86_64"

echo "=== Generating Checksums ==="

mkdir -p "$ARTIFACT_DIR"
cd "$ARTIFACT_DIR"

# Generate SHA-256 checksums
sha256sum * > checksums.sha256
cat checksums.sha256

# Also generate SHA-512
sha512sum * > checksums.sha512

echo "=== Checksums Generated ==="