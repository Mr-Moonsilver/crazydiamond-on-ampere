#!/usr/bin/env python3
"""Simultaneous 8 x 200k residency & decode qualification gate.

Pure HTTP + /metrics + optional engine.log [FLASH_QUAL_VRAM] parser
(ZERO nvidia-smi / NVML / CUDA queries from the harness).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.request
from typing import Any

_VRAM_RE = re.compile(
    r"\[FLASH_QUAL_VRAM\]\s+rank=(?P<rank>\d+)\s+pp=(?P<pp>\d+)\s+tp=(?P<tp>\d+)\s+"
    r"phase=(?P<phase>\S+)\s+min_free_mib=(?P<min_free>[0-9.]+)\s+"
    r"run_min_free_mib=(?P<run_min>[0-9.]+)\s+total_mib=(?P<total>[0-9.]+)"
)


def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "preemptions": 0.0,
        "running": 0.0,
        "waiting": 0.0,
        "gen_tokens": 0.0,
        "spec_drafts": 0.0,
        "spec_draft_tokens": 0.0,
        "spec_accepted_tokens": 0.0,
        "by_source": {},
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        val_s = line.rsplit(" ", 1)[-1]
        try:
            val = float(val_s)
        except ValueError:
            continue
        if line.startswith("vllm:num_preemptions_total"):
            out["preemptions"] += val
        elif line.startswith("vllm:num_requests_running"):
            out["running"] += val
        elif line.startswith("vllm:num_requests_waiting"):
            out["waiting"] += val
        elif line.startswith("vllm:generation_tokens_total"):
            out["gen_tokens"] += val
        elif line.startswith("vllm:spec_decode_num_drafts_total"):
            out["spec_drafts"] += val
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total"):
            out["spec_draft_tokens"] += val
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            out["spec_accepted_tokens"] += val
        elif line.startswith("vllm:prompt_tokens_by_source_total"):
            for src in ("external_kv_transfer", "local_cache_hit", "local_compute"):
                if f'source="{src}"' in line:
                    out["by_source"][src] = out["by_source"].get(src, 0.0) + val
    return out


def scrape_metrics(metrics_url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(metrics_url.rstrip("/") + "/metrics", timeout=10) as r:
            return parse_prometheus_metrics(r.read().decode("utf-8", "replace"))
    except Exception:
        return parse_prometheus_metrics("")


def summarize_hold_metrics(
    m_hold0: dict[str, Any],
    m_hold1: dict[str, Any],
    hold_wall_s: float,
    streams: int,
    client_sse_chunks_hold: int,
) -> dict[str, Any]:
    wall = max(1e-6, float(hold_wall_s))
    gen_tok = max(0.0, float(m_hold1["gen_tokens"]) - float(m_hold0["gen_tokens"]))
    drafts = max(0.0, float(m_hold1["spec_drafts"]) - float(m_hold0["spec_drafts"]))
    draft_tok = max(0.0, float(m_hold1["spec_draft_tokens"]) - float(m_hold0["spec_draft_tokens"]))
    acc_tok = max(0.0, float(m_hold1["spec_accepted_tokens"]) - float(m_hold0["spec_accepted_tokens"]))
    agg_tps = gen_tok / wall
    return {
        "hold_wall_s": round(wall, 3),
        "server_gen_tokens": round(gen_tok, 1),
        "server_agg_decode_tps": round(agg_tps, 2),
        "server_per_stream_decode_tps": round(agg_tps / max(1, int(streams)), 2),
        "spec_drafts": round(drafts, 1),
        "spec_draft_tokens": round(draft_tok, 1),
        "spec_accepted_tokens": round(acc_tok, 1),
        "mean_acceptance_length": round(1.0 + acc_tok / drafts, 3) if drafts > 0 else None,
        "draft_acceptance_rate": round(acc_tok / draft_tok, 4) if draft_tok > 0 else None,
        "client_sse_chunks_hold": int(client_sse_chunks_hold),
        "client_sse_chunks_per_s": round(client_sse_chunks_hold / wall, 2),
    }


def parse_qual_vram_lines(lines: list[str]) -> dict[str, Any]:
    per_rank: dict[str, dict[str, Any]] = {}
    for line in lines:
        m = _VRAM_RE.search(line)
        if not m:
            continue
        rk = m.group("rank")
        phase = m.group("phase")
        mf = float(m.group("min_free"))
        tot = float(m.group("total"))
        entry = per_rank.setdefault(
            rk,
            {
                "pp": int(m.group("pp")),
                "tp": int(m.group("tp")),
                "total_mib": tot,
                "min_free_mib": mf,
                "min_free_by_phase": {},
                "samples": 0,
            },
        )
        entry["samples"] += 1
        if mf < entry["min_free_mib"]:
            entry["min_free_mib"] = mf
        prev = entry["min_free_by_phase"].get(phase)
        if prev is None or mf < prev:
            entry["min_free_by_phase"][phase] = mf
    return per_rank


def check_vram_ranks(vram_min_free: dict[str, Any], expect_ranks: int) -> bool:
    if expect_ranks <= 0:
        return True
    return len(vram_min_free) >= expect_ranks and all(
        int(entry.get("samples", 0)) >= 1 for entry in vram_min_free.values()
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="qwen38-w8a8-tp4")
    ap.add_argument("--key-env", default="VLLM_API_KEY")
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=167999)
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--hold-s", type=float, default=60.0)
    ap.add_argument("--engine-log", default="", help="Optional engine.log path to parse [FLASH_QUAL_VRAM] lines.")
    ap.add_argument(
        "--expect-vram-ranks",
        type=int,
        default=None,
        help="Require at least N ranks with [FLASH_QUAL_VRAM] lines (default: 4 when --engine-log is set, else 0).",
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    api_key = os.environ.get(args.key_env, "").strip()
    log_offset = os.path.getsize(args.engine_log) if (args.engine_log and os.path.isfile(args.engine_log)) else 0
    m0 = scrape_metrics(args.metrics_url)

    # Unique per-stream token-id prompts (cold by construction, exact length = prompt_tokens).
    salt_base = secrets.randbelow(10000) + 1000
    all_decoding = threading.Event()
    stop_hold = threading.Event()
    lock = threading.Lock()
    state: dict[int, dict[str, Any]] = {
        i: {
            "decoding": False,
            "first_tok_t": None,
            "sse_chunks_total": 0,
            "sse_chunks_hold": 0,
            "usage_tokens_at_hold_start": None,
            "usage_tokens_last": None,
            "usage_tokens_hold": None,
            "err": None,
        }
        for i in range(args.streams)
    }
    hold_start: list[float | None] = [None]

    def run_stream(idx: int) -> None:
        prompt_ids = [salt_base + idx * 17 + (j % 4096) + 500 for j in range(args.prompt_tokens)]
        body = {
            "model": args.model,
            "prompt": prompt_ids,
            "max_tokens": args.max_tokens,
            "min_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "cache_salt": f"fit200k-{secrets.token_hex(4)}-{idx}",
        }
        hdrs = {"Content-Type": "application/json"}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{args.url.rstrip('/')}/v1/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                for raw in resp:
                    if stop_hold.is_set():
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    usage = d.get("usage") or {}
                    comp_tok = usage.get("completion_tokens")
                    ch = (d.get("choices") or [{}])[0]
                    if ch.get("text") or comp_tok is not None:
                        now = time.monotonic()
                        with lock:
                            st = state[idx]
                            if comp_tok is not None:
                                st["usage_tokens_last"] = int(comp_tok)
                            if ch.get("text"):
                                st["sse_chunks_total"] += 1
                                if not st["decoding"]:
                                    st["decoding"] = True
                                    st["first_tok_t"] = round(now - t0, 2)
                                    print(f"[stream {idx}] DECODING ttft={st['first_tok_t']}s", flush=True)
                                    if all(v["decoding"] for v in state.values()) and hold_start[0] is None:
                                        hold_start[0] = now
                                        for v in state.values():
                                            v["usage_tokens_at_hold_start"] = v["usage_tokens_last"]
                                        all_decoding.set()
                                        print(f"[ALL {args.streams} DECODING] starting {args.hold_s}s hold", flush=True)
                                elif hold_start[0] is not None:
                                    st["sse_chunks_hold"] += 1
        except Exception as e:
            if not stop_hold.is_set():
                with lock:
                    state[idx]["err"] = f"{type(e).__name__}: {e}"
                print(f"[stream {idx}] ERROR: {e}", flush=True)

    t_wall0 = time.monotonic()
    m_hold0: dict[str, Any] | None = None
    m_hold1: dict[str, Any] | None = None
    hold_t0 = hold_t1 = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.streams) as ex:
        futs = [ex.submit(run_stream, i) for i in range(args.streams)]
        if all_decoding.wait(timeout=900):
            m_hold0 = scrape_metrics(args.metrics_url)
            hold_t0 = time.monotonic()
            time.sleep(args.hold_s)
            m_hold1 = scrape_metrics(args.metrics_url)
            hold_t1 = time.monotonic()
        stop_hold.set()
        for f in futs:
            try:
                f.result(timeout=30)
            except Exception:
                pass

    for st in state.values():
        if st["usage_tokens_last"] is not None and st["usage_tokens_at_hold_start"] is not None:
            st["usage_tokens_hold"] = st["usage_tokens_last"] - st["usage_tokens_at_hold_start"]

    # Wait briefly for drain.
    for _ in range(30):
        mc = scrape_metrics(args.metrics_url)
        if mc["running"] == 0 and mc["waiting"] == 0:
            break
        time.sleep(1)
    m1 = scrape_metrics(args.metrics_url)
    preemptions_delta = m1["preemptions"] - m0["preemptions"]
    src_delta = {
        k: m1["by_source"].get(k, 0.0) - m0["by_source"].get(k, 0.0)
        for k in ("external_kv_transfer", "local_cache_hit", "local_compute")
    }
    sse_sum = sum(v["sse_chunks_hold"] for v in state.values())
    hold_metrics = (
        summarize_hold_metrics(m_hold0, m_hold1, hold_t1 - hold_t0, args.streams, sse_sum)
        if (m_hold0 is not None and m_hold1 is not None)
        else None
    )
    expect_vram_ranks = (
        int(args.expect_vram_ranks)
        if args.expect_vram_ranks is not None
        else (4 if args.engine_log else 0)
    )
    vram_min_free: dict[str, Any] = {}
    if args.engine_log and os.path.isfile(args.engine_log):
        with open(args.engine_log, "r", encoding="utf-8", errors="replace") as lf:
            lf.seek(log_offset)
            vram_min_free = parse_qual_vram_lines(lf.read().splitlines())
    vram_ok = check_vram_ranks(vram_min_free, expect_vram_ranks)

    ok = (
        all_decoding.is_set()
        and all(v["err"] is None and v["decoding"] and v["sse_chunks_hold"] >= 1 for v in state.values())
        and preemptions_delta == 0.0
        and vram_ok
    )
    res: dict[str, Any] = {
        "ok": ok,
        "streams": args.streams,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "hold_s": args.hold_s,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "all_decoding": all_decoding.is_set(),
        "preemptions_delta": preemptions_delta,
        "prompt_tokens_by_source_delta": src_delta,
        "hold_metrics": hold_metrics,
        "vram_ranks_expected": expect_vram_ranks,
        "vram_ranks_seen": len(vram_min_free),
        "vram_ok": vram_ok,
        "vram_min_free_mib": vram_min_free or None,
        "per_stream": state,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)
    print("FIT200K_RESULT=" + ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
