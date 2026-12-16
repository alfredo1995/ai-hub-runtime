#!/bin/bash
# Download the SmolLM2-135M GGUF, preferring the AI HUB archived release
# (ai-hub-models) and falling back to the public conversion it was
# archived from. The SHA-256 is verified in BOTH cases; a checksum
# mismatch is a hard failure (no fallback on tampered/corrupt bytes).
#
# Usage: download-model.sh <output-file> [gh-token-file]
# Environment:
#   MODEL_SHA256       expected SHA-256 (required)
#   MODEL_RELEASE_URL  AI HUB archived release asset URL
#   MODEL_FALLBACK_URL public bartowski GGUF URL (same bytes, verified)
set -euo pipefail

OUT="${1:?usage: download-model.sh <output-file> [gh-token-file]}"
TOKEN_FILE="${2:-}"
EXPECTED_SHA="${MODEL_SHA256:?MODEL_SHA256 is required}"
RELEASE_URL="${MODEL_RELEASE_URL:-https://github.com/alfredo1995/ai-hub-models/releases/download/smollm2-135m-q4_k_m-2026-12-13/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
FALLBACK_URL="${MODEL_FALLBACK_URL:-https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf}"

TMP="${OUT}.tmp"
mkdir -p "$(dirname "$OUT")"
rm -f "$TMP"

TOKEN=""
if [ -n "$TOKEN_FILE" ] && [ -s "$TOKEN_FILE" ]; then
  TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
fi

verify_and_install() {
  local source_label="$1"
  if ! echo "$EXPECTED_SHA  $TMP" | sha256sum -c - >/dev/null 2>&1; then
    echo "ERROR: SHA-256 mismatch for model from $source_label" >&2
    exit 1
  fi
  mv "$TMP" "$OUT"
  echo "Model installed from $source_label (SHA-256 verified)"
}

# 1) AI HUB archived release (private repo: needs the token when present).
# With a token, use the GitHub API asset endpoint (the canonical way to
# download private release assets); a plain Bearer header on the
# /releases/download/ URL returns 404. python3 is used only to resolve
# the asset id (it is guaranteed in the slim runtime stage).
curl_args=(-fL --retry 3 --retry-delay 2 -o "$TMP")
resolve_asset_url() {
  MODEL_RELEASE_URL="$RELEASE_URL" python3 - "$TOKEN" <<'PYEOF'
import json, os, re, sys, urllib.request
token = sys.argv[1]
url = os.environ["MODEL_RELEASE_URL"]
m = re.search(r"github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/(.+)$", url)
if not m:
    sys.exit(1)
owner, repo, tag, name = m.groups()
api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
req = urllib.request.Request(api, headers={
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
})
data = json.load(urllib.request.urlopen(req, timeout=30))
asset_id = [a["id"] for a in data["assets"] if a["name"] == name][0]
print(f"https://api.github.com/repos/{owner}/{repo}/releases/assets/{asset_id}")
PYEOF
}
if [ -n "$TOKEN" ]; then
  ASSET_URL=""
  if ASSET_URL="$(resolve_asset_url 2>/dev/null)"; then
    if curl "${curl_args[@]}" -H "Authorization: Bearer $TOKEN" -H "Accept: application/octet-stream" "$ASSET_URL"; then
      verify_and_install "ai-hub-models release (API asset)"
      exit 0
    fi
  fi
  echo "WARNING: AI HUB release download failed; trying public source" >&2
elif curl "${curl_args[@]}" "$RELEASE_URL"; then
  verify_and_install "ai-hub-models release"
  exit 0
else
  echo "WARNING: AI HUB release unavailable (private repo without token?); trying public source" >&2
fi

# 2) Public fallback: same file the archive was taken from, SHA-verified.
rm -f "$TMP"
curl "${curl_args[@]}" "$FALLBACK_URL"
verify_and_install "public bartowski GGUF (fallback)"
