#!/bin/bash
# End-to-end Docker test: build (unless SKIP_BUILD=1), run the gateway
# under a 512 MB memory limit (Render-free envelope), exercise the HTTP
# API with tests/integration_gateway.py, restart the container and
# re-check health + one generation.
#
# Usage:
#   GH_TOKEN_FILE=/path/to/token ./scripts/test-docker.sh
#   SKIP_BUILD=1 IMAGE=ai-hub-runtime:03.3 ./scripts/test-docker.sh
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-ai-hub-runtime:03.3}"
NAME="${NAME:-ai-hub-runtime-test}"
HOST_PORT="${HOST_PORT:-17860}"
MEMORY_LIMIT="${MEMORY_LIMIT:-512m}"
TOKEN="${TEST_TOKEN:-$(openssl rand -hex 32)}"

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  GH_TOKEN_FILE="${GH_TOKEN_FILE:-}" IMAGE="$IMAGE" ./scripts/build-docker.sh
fi

cleanup
echo "Starting $NAME (memory limit $MEMORY_LIMIT, port 127.0.0.1:$HOST_PORT)..."
docker run -d --name "$NAME" \
  --memory="$MEMORY_LIMIT" \
  -p "127.0.0.1:$HOST_PORT:7860" \
  -e AI_HUB_INFERENCE_TOKEN="$TOKEN" \
  -e REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-180}" \
  "$IMAGE" >/dev/null

wait_health() {
  local deadline=$((SECONDS + 240))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if curl -fsS "http://127.0.0.1:$HOST_PORT/health" >/dev/null 2>&1; then
      return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
      echo "ERROR: container exited early" >&2
      docker logs "$NAME" 2>&1 | tail -100 >&2
      return 1
    fi
    sleep 2
  done
  echo "ERROR: gateway did not become healthy in time" >&2
  docker logs "$NAME" 2>&1 | tail -100 >&2
  return 1
}

echo "Waiting for health..."
wait_health
curl -fsS "http://127.0.0.1:$HOST_PORT/health"
echo

echo "Running integration checks..."
BASE_URL="http://127.0.0.1:$HOST_PORT" TEST_TOKEN="$TOKEN" \
  python3 tests/integration_gateway.py

echo "Memory usage after load:"
docker stats --no-stream --format 'name={{.Name}} mem={{.MemUsage}} mem%={{.MemPerc}} cpu={{.CPUPerc}}' "$NAME" || true
docker exec "$NAME" sh -c 'cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || echo "memory.peak unavailable"' | sed 's/^/cgroup memory peak bytes: /'

echo "Restarting container..."
docker restart "$NAME" >/dev/null
wait_health
echo "Post-restart quick check..."
BASE_URL="http://127.0.0.1:$HOST_PORT" TEST_TOKEN="$TOKEN" \
  python3 tests/integration_gateway.py --quick

echo "DOCKER_TEST_OK"
