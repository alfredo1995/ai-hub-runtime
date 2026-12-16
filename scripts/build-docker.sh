#!/bin/bash
# Clean (no-cache) Docker build of the AI HUB runtime gateway.
#
# Usage:
#   GH_TOKEN_FILE=/path/to/token ./scripts/build-docker.sh
#   IMAGE=ai-hub-runtime:test LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=1 ./scripts/build-docker.sh
#
# The GitHub token (able to read the private ai-hub-mirror-llama-cpp and
# ai-hub-models repos) is passed as a BuildKit secret mount only; it is
# never baked into an image layer or echoed. TLS verification stays on.
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-ai-hub-runtime:03.3}"
SECRET_ARGS=()
BUILD_ARGS=()

if [ -n "${GH_TOKEN_FILE:-}" ] && [ -s "$GH_TOKEN_FILE" ]; then
  SECRET_ARGS=(--secret "id=gh_token,src=$GH_TOKEN_FILE")
  echo "Using gh_token build secret (contents not shown)"
else
  echo "WARNING: no GH_TOKEN_FILE; private mirror/release access will fail unless fallback is enabled"
fi

if [ -n "${LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK:-}" ]; then
  BUILD_ARGS+=(--build-arg "LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=$LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK")
fi

echo "Building $IMAGE (linux/amd64, no cache)..."
docker build --no-cache --platform linux/amd64 \
  "${SECRET_ARGS[@]}" "${BUILD_ARGS[@]}" \
  -t "$IMAGE" .
echo "BUILD_OK image=$IMAGE"
docker image inspect "$IMAGE" --format 'id={{.Id}} arch={{.Architecture}} os={{.Os}} size={{.Size}}'
