#!/usr/bin/env python3
"""Black-box integration checks against a REAL gateway container.

Stdlib-only (http.client), so it runs anywhere python3 exists:

    BASE_URL=http://127.0.0.1:17860 TEST_TOKEN=... python3 tests/integration_gateway.py
    ... --quick        # health + auth + one short generation (post-restart)
    ... --queue-timeout-test   # expects MAX_CONCURRENT=1 / QUEUE_TIMEOUT=1 container
    TIMEOUT_TEST=1 ...         # expects REQUEST_TIMEOUT small (e.g. 3s) container

Every case prints PASS/FAIL with evidence (status codes, TTFT, tok/s).
The script exits non-zero if any case fails; skipped optional cases are
reported as SKIP, never as PASS.
"""

import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:7860")
TOKEN = os.environ.get("TEST_TOKEN", "")
MODEL_ID = "smollm2-135m-instruct"

parsed = urllib.parse.urlparse(BASE_URL)
HOST = parsed.hostname or "127.0.0.1"
PORT = parsed.port or 7860

results = []


def record(name, ok, detail="", skip=False):
    status = "SKIP" if skip else ("PASS" if ok else "FAIL")
    results.append((name, status))
    print(f"CASE {name} {status} {detail}", flush=True)


def auth_headers(extra=None):
    headers = {"Content-Type": "application/json"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    if extra:
        headers.update(extra)
    return headers


def request(method, path, body=None, headers=None, timeout=120):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request(
            method, path,
            body=json.dumps(body) if body is not None else None,
            headers=headers or {},
        )
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def parse_body(data):
    try:
        return json.loads(data.decode("utf-8", errors="ignore"))
    except ValueError:
        return {}


def stream_lines(path, body, headers, collected, timeout=180):
    """Collect (monotonic_ts, line) until EOF; returns HTTP status."""
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(body), headers=headers)
        resp = conn.getresponse()
        status = resp.status
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="ignore").rstrip("\r\n")
            if text:
                collected.append((time.monotonic(), text))
        return status
    finally:
        conn.close()


def sse_chunks(collected):
    chunks = []
    for _ts, line in collected:
        if not line.startswith("data: "):
            chunks.append(("BAD_PREFIX", line))
        elif line.startswith("data: data:"):
            chunks.append(("DOUBLE_PREFIX", line))
        elif line[len("data: "):] == "[DONE]":
            chunks.append(("[DONE]", None))
        else:
            try:
                chunks.append(("CHUNK", json.loads(line[len("data: "):])))
            except ValueError:
                chunks.append(("BAD_JSON", line))
    return chunks


def assembled_text(chunks):
    out = []
    for kind, obj in chunks:
        if kind == "CHUNK":
            choices = obj.get("choices") or []
            if choices:
                out.append((choices[0].get("delta") or {}).get("content") or "")
    return "".join(out)


def chat_payload(content, stream=False, max_tokens=64, model=MODEL_ID):
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": stream,
        "seed": 42,
    }


def case_health():
    status, _h, data = request("GET", "/health", timeout=30)
    body = parse_body(data)
    ok = status == 200 and body.get("status") == "healthy" and body.get("upstream_ready") is True
    record("health_200", ok, f"status={status} body={body}")
    return ok


def case_models_auth():
    s1, _h, _d = request("GET", "/v1/models", timeout=30)
    record("models_no_token_401", s1 == 401, f"status={s1}")
    s2, _h, _d = request(
        "GET", "/v1/models",
        headers={"Authorization": "Bearer wrong-token-for-integration"},
        timeout=30,
    )
    record("models_wrong_token_401", s2 == 401, f"status={s2}")
    s3, _h, data = request("GET", "/v1/models", headers=auth_headers(), timeout=30)
    body = parse_body(data)
    entries = {m.get("id"): m for m in body.get("data", [])}
    entry = entries.get(MODEL_ID, {})
    ok = s3 == 200 and entry.get("loaded") is True
    record("models_ok_loaded_flag", ok, f"status={s3} model={MODEL_ID} loaded={entry.get('loaded')}")
    return ok


def case_unknown_model():
    status, _h, data = request(
        "POST", "/v1/chat/completions",
        chat_payload("hi", model="model-that-does-not-exist"),
        headers=auth_headers(), timeout=30,
    )
    record("unknown_model_404", status == 404, f"status={status}")
    return status == 404


def case_nonstream():
    started = time.monotonic()
    status, _h, data = request(
        "POST", "/v1/chat/completions",
        chat_payload("What is the capital of France? Answer briefly.", max_tokens=32),
        headers=auth_headers(), timeout=120,
    )
    elapsed = time.monotonic() - started
    body = parse_body(data)
    content = ""
    usage = body.get("usage") or {}
    try:
        content = body["choices"][0]["message"]["content"]
    except Exception:
        pass
    ok = status == 200 and "paris" in content.lower() and body.get("model") == MODEL_ID
    record(
        "nonstream_generation",
        ok,
        f"status={status} elapsed={elapsed:.2f}s completion_tokens={usage.get('completion_tokens')} "
        f"model={body.get('model')} content={content[:80]!r}",
    )
    return ok


def case_stream():
    collected = []
    started = time.monotonic()
    status = stream_lines(
        "/v1/chat/completions",
        chat_payload("What is the capital of France? Answer briefly.", stream=True, max_tokens=48),
        auth_headers(),
        collected,
    )
    total = time.monotonic() - started
    chunks = sse_chunks(collected)
    kinds = [k for k, _ in chunks]
    text = assembled_text(chunks)
    done_count = kinds.count("[DONE]")

    first_content_ts = None
    final_chunk = None
    usage = None
    metrics = {}
    for (ts, _line), (kind, obj) in zip(collected, chunks):
        if kind != "CHUNK":
            continue
        choices = obj.get("choices") or [{}]
        delta = choices[0].get("delta") or {}
        if first_content_ts is None and delta.get("content"):
            first_content_ts = ts - started
        if choices[0].get("finish_reason"):
            final_chunk = obj
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("ai_hub_metrics"):
            metrics = obj["ai_hub_metrics"]

    completion_tokens = (usage or {}).get("completion_tokens")
    gen_seconds = max(total - (first_content_ts or 0), 0.001)
    tps = (completion_tokens / gen_seconds) if completion_tokens else None
    ttft = metrics.get("ttft_ms")
    incremental = (
        first_content_ts is not None
        and first_content_ts < total * 0.9
        and total > 0.05
    )
    ok = (
        status == 200
        and done_count == 1
        and kinds[-1] == "[DONE]"
        and "BAD_PREFIX" not in kinds
        and "DOUBLE_PREFIX" not in kinds
        and "BAD_JSON" not in kinds
        and "paris" in text.lower()
        and incremental
    )
    record(
        "stream_true_incremental",
        ok,
        f"status={status} total={total:.2f}s ttft_client={first_content_ts and round(first_content_ts,3)}s "
        f"ttft_server_ms={ttft} completion_tokens={completion_tokens} "
        f"tok/s={tps and round(tps,1)} chunks={len(chunks)} text={text[:80]!r}",
    )
    return ok


def case_cancel():
    collected = []
    outcome = {}

    def consume():
        try:
            outcome["status"] = stream_lines(
                "/v1/chat/completions",
                chat_payload(
                    "Tell me a very long story about a robot learning to paint, in detail.",
                    stream=True, max_tokens=600,
                ),
                auth_headers({"X-AI-Hub-Request-Id": "integration-cancel-1"}),
                collected,
                timeout=120,
            )
        except Exception as exc:  # recorded, then asserted below
            outcome["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    first_content_seen = False
    while time.monotonic() < deadline:
        for _ts, line in collected:
            if '"content":' in line and '"role"' not in line:
                first_content_seen = True
                break
        if first_content_seen:
            break
        time.sleep(0.1)
    if not first_content_seen:
        record("stream_cancel_endpoint", False, "stream never produced content")
        return False

    status, _h, data = request(
        "POST", "/v1/requests/integration-cancel-1/cancel", {},
        headers=auth_headers(), timeout=30,
    )
    body = parse_body(data)
    thread.join(timeout=20)
    alive = thread.is_alive()
    chunks = sse_chunks(collected)
    cancelled_chunk = any(
        kind == "CHUNK" and (obj.get("error") or {}).get("type") == "cancelled_error"
        for kind, obj in chunks
    )
    record(
        "stream_cancel_endpoint",
        status == 202
        and body.get("cancelled") is True
        and not alive
        and "error" not in outcome,
        f"cancel_status={status} cancelled={body.get('cancelled')} thread_alive={alive} "
        f"cancelled_chunk={cancelled_chunk} outcome={outcome}",
    )

    # Gateway must serve a fresh generation immediately afterwards.
    s2, _h, data2 = request(
        "POST", "/v1/chat/completions",
        chat_payload("What is 2+2? Answer briefly.", max_tokens=16),
        headers=auth_headers(), timeout=120,
    )
    body2 = parse_body(data2)
    content2 = ""
    try:
        content2 = body2["choices"][0]["message"]["content"]
    except Exception:
        pass
    record("post_cancel_generation_ok", s2 == 200 and bool(content2), f"status={s2} content={content2[:60]!r}")
    return status == 202 and not alive


def case_disconnect():
    collected = []
    conn = http.client.HTTPConnection(HOST, PORT, timeout=60)
    got_content = False
    try:
        conn.request(
            "POST", "/v1/chat/completions",
            body=json.dumps(chat_payload(
                "Tell me a very long story about mountains and rivers, in detail.",
                stream=True, max_tokens=600,
            )),
            headers=auth_headers(),
        )
        resp = conn.getresponse()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="ignore")
            if '"content":' in text and '"role"' not in text:
                got_content = True
                break
    finally:
        conn.close()  # abrupt disconnect mid-generation
    time.sleep(1.0)
    s2, _h, _d = request("GET", "/health", timeout=30)
    record(
        "disconnect_releases_and_recovers",
        got_content and s2 == 200,
        f"got_content_before_close={got_content} health_after={s2}",
    )
    return got_content and s2 == 200


def case_concurrency():
    def one(i):
        status, _h, data = request(
            "POST", "/v1/chat/completions",
            chat_payload(f"What is {i}+{i}? Answer briefly.", max_tokens=16),
            headers=auth_headers(), timeout=180,
        )
        body = parse_body(data)
        try:
            content = body["choices"][0]["message"]["content"]
        except Exception:
            content = ""
        return status == 200 and bool(content)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(one, [1, 2, 3, 4]))
    elapsed = time.monotonic() - started
    record(
        "concurrency_4",
        all(outcomes),
        f"outcomes={outcomes} wall={elapsed:.2f}s",
    )
    return all(outcomes)


def case_queue_timeout():
    def one(_i):
        status, _h, _d = request(
            "POST", "/v1/chat/completions",
            chat_payload(
                "Tell me a long detailed story about the sea.",
                stream=True, max_tokens=400,
            ),
            headers=auth_headers(), timeout=60,
        )
        return status

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(one, range(6)))
    ok = 429 in statuses
    record("queue_timeout_429", ok, f"statuses={statuses} (container must run MAX_CONCURRENT=1 QUEUE_TIMEOUT=1)")
    return ok


def case_timeout():
    collected = []
    started = time.monotonic()
    stream_lines(
        "/v1/chat/completions",
        chat_payload(
            "Tell me an extremely long detailed story, chapter by chapter.",
            stream=True, max_tokens=2000,
        ),
        auth_headers(),
        collected,
        timeout=60,
    )
    elapsed = time.monotonic() - started
    chunks = sse_chunks(collected)
    has_timeout = any(
        kind == "CHUNK"
        and ((obj.get("error") or {}).get("type") == "timeout_error"
             or (obj.get("choices") or [{}])[0].get("finish_reason") == "error")
        for kind, obj in chunks
    )
    record(
        "overall_timeout_error_chunk",
        has_timeout and elapsed < 40,
        f"elapsed={elapsed:.2f}s timeout_chunk={has_timeout}",
    )
    return has_timeout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="health + auth + one short generation")
    parser.add_argument("--queue-timeout-test", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated subset: timeout,queue-timeout")
    args = parser.parse_args()

    if not TOKEN:
        print("TEST_TOKEN is required", file=sys.stderr)
        return 2

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        # Dedicated-container cases (special env on the gateway side).
        ok = True
        if "queue-timeout" in only:
            ok = case_queue_timeout() and ok
        if "timeout" in only:
            ok = case_timeout() and ok
    elif args.quick:
        ok = case_health()
        ok = case_models_auth() and ok
        ok = case_nonstream() and ok
    else:
        ok = case_health()
        ok = case_models_auth() and ok
        ok = case_unknown_model() and ok
        ok = case_nonstream() and ok
        ok = case_stream() and ok
        ok = case_cancel() and ok
        ok = case_disconnect() and ok
        ok = case_concurrency() and ok
        if args.queue_timeout_test:
            ok = case_queue_timeout() and ok
        if os.environ.get("TIMEOUT_TEST") == "1":
            ok = case_timeout() and ok
        else:
            record("overall_timeout_error_chunk", False, "TIMEOUT_TEST=1 not set", skip=True)

    failed = [n for n, s in results if s == "FAIL"]
    print(f"SUMMARY pass={sum(1 for _, s in results if s == 'PASS')} "
          f"fail={len(failed)} skip={sum(1 for _, s in results if s == 'SKIP')}")
    if failed:
        print(f"FAILED CASES: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
