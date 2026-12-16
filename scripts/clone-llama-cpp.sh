#!/bin/bash
# Clone llama.cpp from the AI HUB mirror (ai-hub-mirror-llama-cpp) at a
# pinned, verified commit. TLS verification is NEVER disabled.
#
# Usage: clone-llama-cpp.sh <dest-dir> [gh-token-file]
#   dest-dir     target directory (created by this script)
#   gh-token-file optional file containing a GitHub token able to read the
#                private mirror. When absent and the mirror is private,
#                the clone fails unless LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=1.
#
# Environment:
#   LLAMA_CPP_REPO                  mirror git URL
#   LLAMA_CPP_COMMIT                pinned mirror commit SHA (verified)
#   LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK  "1" to allow ggml-org fallback
#   LLAMA_CPP_UPSTREAM_TAG          upstream tag used only for the fallback
#   LLAMA_CPP_UPSTREAM_COMMIT       commit the fallback tag must resolve to
set -euo pipefail

DEST="${1:?usage: clone-llama-cpp.sh <dest-dir> [gh-token-file]}"
TOKEN_FILE="${2:-}"

REPO="${LLAMA_CPP_REPO:-https://github.com/alfredo1995/ai-hub-mirror-llama-cpp.git}"
COMMIT="${LLAMA_CPP_COMMIT:-7c585224c3f3fda2f355cb543220d1fd8740b200}"
ALLOW_FALLBACK="${LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK:-0}"
UPSTREAM_REPO="https://github.com/ggml-org/llama.cpp.git"
UPSTREAM_TAG="${LLAMA_CPP_UPSTREAM_TAG:-b13171}"
UPSTREAM_COMMIT="${LLAMA_CPP_UPSTREAM_COMMIT:-88405c1afe4557e6e90e078650d94d61a3a568aa}"

TOKEN=""
if [ -n "$TOKEN_FILE" ] && [ -s "$TOKEN_FILE" ]; then
  TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
fi

fetch_sha() {
  local url="$1" sha="$2"
  rm -rf .git
  git init -q . || return 1
  git remote add origin "$url" || return 1
  local -a git_auth=()
  if [ -n "$TOKEN" ]; then
    # Sent as a header on the fetch itself only: never embedded in the
    # remote URL, persisted config, or logs.
    local basic
    basic="$(printf 'x-access-token:%s' "$TOKEN" | base64 -w0)"
    git_auth=(-c "http.extraHeader=Authorization: Basic $basic")
  fi
  # TLS certificate verification stays enabled (explicit).
  git "${git_auth[@]}" -c http.sslVerify=true fetch -q --depth 1 origin "$sha" || return 1
  git checkout -q --detach FETCH_HEAD || return 1
  local actual
  actual="$(git rev-parse HEAD)" || return 1
  if [ "$actual" != "$sha" ]; then
    echo "ERROR: llama.cpp commit mismatch: expected $sha, got $actual" >&2
    return 2
  fi
  echo "llama.cpp checked out at verified commit $sha"
  return 0
}

mkdir -p "$DEST"
cd "$DEST"

set +e
fetch_sha "$REPO" "$COMMIT"
rc=$?
set -e
if [ "$rc" -eq 0 ]; then
  exit 0
fi
if [ "$rc" -eq 2 ]; then
  echo "ERROR: mirror commit mismatch is a hard failure" >&2
  exit 1
fi

echo "WARNING: could not fetch pinned mirror commit $COMMIT from $REPO" >&2
if [ "$ALLOW_FALLBACK" = "1" ]; then
  echo "Falling back to upstream tag $UPSTREAM_TAG (explicitly enabled)" >&2
  fetch_sha "$UPSTREAM_REPO" "$UPSTREAM_COMMIT"
else
  echo "ERROR: upstream fallback disabled (set LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=1 to allow ggml-org/llama.cpp@$UPSTREAM_TAG)" >&2
  exit 1
fi
