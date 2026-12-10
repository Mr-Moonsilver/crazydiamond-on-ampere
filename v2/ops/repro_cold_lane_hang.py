#!/usr/bin/env python3
"""Cold-start repro & startup canary for concurrent prefill-lane beside active decoders.

Sends 3 concurrent decode requests and, while they are actively decoding, fires 1 long
prompt (>= 2,600 tokens, well above min_tokens=1664) so it enters the background prefill
lane beside live decoders. Verifies all 4 succeed, exact recall on the long prompt, and
positive external_kv_transfer delta in /metrics.

Expected bench matrix (cold engine, before any prior long prompt):
- v2-prod-r1: HANG / timeout (first prefill-lane Triton JIT during concurrent decode)
- v2-prod-r2: PASS (0 hangs, external_kv_transfer > 0, exact recall)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import secrets
import sys
import time
from typing import Any, Callable
from urllib.parse import urlsplit


def _http_call(
    method: str,
    base: str,
    path: str,
    body: dict[str, Any] | None = None,
    key: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], bytes]:
    u = urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        hdrs = dict(headers or {})
        if key:
            hdrs.setdefault("Authorization", "Bearer " + key)
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        rh = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, rh, raw
    finally:
        conn.close()


def build_long_lane_prompt(secret_code: str, filler_repeats: int = 240) -> str:
    """Build a >= 2,600-token deterministic prompt guaranteed to exceed min_tokens=1664."""
    filler = "The quick amber falcon glides calmly over northern alpine valleys at dawn. " * filler_repeats
    return (
        f"Remember exact code {secret_code}. "
        f"{filler}"
        f"Reply ONLY with the exact code {secret_code}."
    )


def run_concurrent_lane_workload(
    base_url: str,
    model: str,
    *,
    key: str | None = None,
    num_decoders: int = 3,
    decoder_max_tokens: int = 160,
    filler_repeats: int = 240,
    long_delay_s: float = 0.25,
    timeout_s: float = 60.0,
    tag_prefix: str = "v2-lane-canary",
    call_fn: Callable[..., tuple[int, dict[str, str], bytes]] = _http_call,
) -> dict[str, Any]:
    """Run num_decoders active decodes concurrently with 1 long prefill-lane prompt."""
    secret_code = f"LANE-{secrets.token_hex(4).upper()}"
    results: dict[str, Any] = {"secret_code": secret_code, "decoders": [], "long": None, "ok": False}

    def _run_decoder(idx: int) -> dict[str, Any]:
        tag = f"{tag_prefix}-dec{idx}-{secrets.token_hex(3)}"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": f"Write numbers 1 to 100 separated by commas (stream {idx})."}],
            "temperature": 0,
            "max_tokens": decoder_max_tokens,
            "seed": 17 + idx,
            "chat_template_kwargs": {"enable_thinking": False},
            "request_id": tag,
        }
        t0 = time.monotonic()
        try:
            code, hdr, raw = call_fn(
                "POST", base_url, "/v1/chat/completions", body, key=key, headers={"x-request-id": tag}, timeout=timeout_s
            )
            dt = round(time.monotonic() - t0, 3)
            if code != 200:
                return {"idx": idx, "http": code, "ok": False, "latency_s": dt, "error": f"http {code}"}
            v = json.loads(raw)
            ch = (v.get("choices") or [{}])[0]
            fr = ch.get("finish_reason")
            ok = fr in ("stop", "length")
            return {
                "idx": idx,
                "http": code,
                "ok": ok,
                "finish_reason": fr,
                "latency_s": dt,
                "gw_id": hdr.get("x-flashnext-request-id"),
                "error": None if ok else f"finish={fr!r}",
            }
        except Exception as exc:
            return {"idx": idx, "http": 0, "ok": False, "latency_s": round(time.monotonic() - t0, 3), "error": str(exc)}

    def _run_long() -> dict[str, Any]:
        if long_delay_s > 0:
            time.sleep(long_delay_s)
        tag = f"{tag_prefix}-long-{secrets.token_hex(3)}"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": build_long_lane_prompt(secret_code, filler_repeats=filler_repeats)}],
            "temperature": 0,
            "max_tokens": 32,
            "seed": 17,
            "chat_template_kwargs": {"enable_thinking": False},
            "request_id": tag,
        }
        t0 = time.monotonic()
        try:
            code, hdr, raw = call_fn(
                "POST", base_url, "/v1/chat/completions", body, key=key, headers={"x-request-id": tag}, timeout=timeout_s
            )
            dt = round(time.monotonic() - t0, 3)
            if code != 200:
                return {"http": code, "ok": False, "latency_s": dt, "error": f"http {code}"}
            v = json.loads(raw)
            ch = (v.get("choices") or [{}])[0]
            txt = ((ch.get("message") or {}).get("content") or "").strip()
            recalled = secret_code.lower() in txt.lower()
            fr = ch.get("finish_reason")
            ok = recalled and fr == "stop"
            return {
                "http": code,
                "ok": ok,
                "recalled": recalled,
                "finish_reason": fr,
                "latency_s": dt,
                "gw_id": hdr.get("x-flashnext-request-id"),
                "prompt_tokens": (v.get("usage") or {}).get("prompt_tokens"),
                "error": None if ok else f"recalled={recalled} finish={fr!r}",
            }
        except Exception as exc:
            return {"http": 0, "ok": False, "latency_s": round(time.monotonic() - t0, 3), "error": str(exc)}

    with ThreadPoolExecutor(max_workers=num_decoders + 1) as pool:
        dec_futs = [pool.submit(_run_decoder, i) for i in range(num_decoders)]
        long_fut = pool.submit(_run_long)
        results["decoders"] = [f.result() for f in dec_futs]
        results["long"] = long_fut.result()

    results["ok"] = all(d["ok"] for d in results["decoders"]) and bool(results["long"] and results["long"]["ok"])
    return results


def _scrape_external_kv(metrics_url: str, timeout: float = 10.0) -> float:
    code, _, raw = _http_call("GET", metrics_url, "/metrics", timeout=timeout)
    if code != 200:
        return -1.0
    total = 0.0
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("vllm:prompt_tokens_by_source_total") and 'source="external_kv_transfer"' in line:
            total += float(line.rsplit(" ", 1)[-1])
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce cold prefill-lane x concurrent-decoder hang (r1=HANG, r2=PASS)")
    ap.add_argument("--url", default="http://127.0.0.1:8099", help="Engine or gateway base URL")
    ap.add_argument("--metrics-url", default="", help="Engine metrics base URL (defaults to --url)")
    ap.add_argument("--model", default="qwen38-w8a8-tp4")
    ap.add_argument("--decoders", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    m_url = args.metrics_url or args.url
    ext0 = _scrape_external_kv(m_url)
    res = run_concurrent_lane_workload(args.url, args.model, num_decoders=args.decoders, timeout_s=args.timeout)
    ext1 = _scrape_external_kv(m_url)
    ext_delta = (ext1 - ext0) if (ext0 >= 0 and ext1 >= 0) else None
    passed = res["ok"] and (ext_delta is None or ext_delta > 0)
    res["external_kv_transfer_delta"] = ext_delta
    res["verdict"] = "PASS" if passed else "HANG_OR_FAIL"
    print(json.dumps(res, indent=2, sort_keys=True))
    print(f"REPRO_RESULT={res['verdict']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
