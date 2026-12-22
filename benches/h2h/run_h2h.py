#!/usr/bin/env python3
"""Apples-to-apples head-to-head benchmark for Oktin, Ollama and llama-server.

Every engine is measured the same way from the client side:
- same model weights family (Qwen2.5-Coder-1.5B-Instruct), same chat prompt,
  greedy decoding (temperature 0), context 2048, same output cap (256 tokens);
- TTFT  = time from request send to first streamed content token;
- decode tok/s = (tokens - 1) / (t_last_token - t_first_token);
- one warm-up request is discarded, then N measured runs are reported.

Usage:
  run_h2h.py --engine oktin  --url http://127.0.0.1:8080 --label oktin-gpu  --runs 3
  run_h2h.py --engine ollama --url http://127.0.0.1:11434 --model qwen2.5-coder:1.5b \
             --num-gpu 0 --label ollama-cpu
  run_h2h.py --engine llama  --url http://127.0.0.1:8081 --label llama-cpu

Results are appended as CSV rows to --out (default: docs/benchmarks/h2h_raw.csv).
"""

import argparse
import csv
import json
import os
import subprocess
import time
import urllib.request


def sample_gpu_power_w():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=1,
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None

PROMPT = (
    "Explain Rust ownership, borrowing and lifetimes in detail, "
    "with short code examples for each concept."
)
MAX_TOKENS = 256


def stream_openai(url, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": True,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    times = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if content:
                times.append(time.perf_counter())
                if len(times) >= MAX_TOKENS:
                    break
    return t0, times


def stream_ollama(url, model, num_gpu, threads):
    options = {"temperature": 0, "num_ctx": 2048, "num_predict": MAX_TOKENS}
    if num_gpu is not None:
        options["num_gpu"] = num_gpu
    if threads:
        options["num_thread"] = threads
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "options": options,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    times = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            obj = json.loads(raw)
            if obj.get("done"):
                break
            if (obj.get("message") or {}).get("content"):
                times.append(time.perf_counter())
                if len(times) >= MAX_TOKENS:
                    break
    return t0, times


def measure(args):
    if args.engine == "ollama":
        return stream_ollama(args.url, args.model, args.num_gpu, args.threads)
    return stream_openai(args.url, args.model)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["oktin", "ollama", "llama"], required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="qwen2.5-coder-1.5b")
    p.add_argument("--label", required=True)
    p.add_argument("--device", required=True, help="cpu | gpu | hybrid")
    p.add_argument("--quant", required=True)
    p.add_argument("--num-gpu", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--vram", default="")
    p.add_argument("--rss", default="")
    p.add_argument("--slo-ttft-ms", type=float, default=100.0)
    p.add_argument("--slo-itl-p99-ms", type=float, default=20.0)
    p.add_argument("--out", default="docs/benchmarks/h2h_raw.csv")
    args = p.parse_args()

    warm_t0, warm_times = measure(args)
    cold_ttft = (warm_times[0] - warm_t0) * 1000 if warm_times else float("nan")
    print(f"[{args.label}] warm-up: {len(warm_times)} tok, first-request TTFT {cold_ttft:.1f} ms")

    new_file = not os.path.exists(args.out)
    slo_pass = 0
    slo_total = 0
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(
                ["label", "engine", "device", "quant", "run", "tokens", "ttft_ms",
                 "decode_tps", "first_request_ttft_ms", "vram_mib", "rss_mb",
                 "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "jitter_p99_p50",
                 "slo_ttft_ok", "slo_itl_ok", "power_w", "tok_per_s_per_w", "mj_per_mtok"]
            )
        for run in range(1, args.runs + 1):
            t0, times = measure(args)
            power_w = sample_gpu_power_w()
            if len(times) < 2:
                print(f"[{args.label}] run {run}: too few tokens ({len(times)})")
                continue
            ttft = (times[0] - t0) * 1000
            tps = (len(times) - 1) / (times[-1] - times[0])
            deltas = sorted((times[i] - times[i - 1]) * 1000 for i in range(1, len(times)))
            def pct(p):
                idx = min(len(deltas) - 1, max(0, int(round((p / 100.0) * (len(deltas) - 1)))))
                return deltas[idx]
            p50, p95, p99 = pct(50), pct(95), pct(99)
            jitter = (p99 / p50) if p50 > 0 else float("nan")
            slo_ttft_ok = ttft <= args.slo_ttft_ms
            slo_itl_ok = p99 <= args.slo_itl_p99_ms
            slo_total += 1
            if slo_ttft_ok and slo_itl_ok:
                slo_pass += 1
            tps_per_w = (tps / power_w) if (power_w and power_w > 0) else None
            mj_per_mtok = (power_w / tps) if (power_w and tps > 0) else None
            pwr_str = (
                f", {power_w:.1f}W ({tps_per_w:.2f} tok/s/W, {mj_per_mtok:.2f} MJ/Mtok)"
                if power_w is not None and tps_per_w is not None and mj_per_mtok is not None
                else ""
            )
            print(
                f"[{args.label}] run {run}: {len(times)} tok, TTFT {ttft:.1f} ms, "
                f"decode {tps:.2f} tok/s, ITL p50/p95/p99 {p50:.2f}/{p95:.2f}/{p99:.2f} ms "
                f"(jitter {jitter:.2f}x, SLO {'PASS' if (slo_ttft_ok and slo_itl_ok) else 'FAIL'}{pwr_str})"
            )
            w.writerow([args.label, args.engine, args.device, args.quant, run, len(times),
                        f"{ttft:.1f}", f"{tps:.2f}", f"{cold_ttft:.1f}", args.vram, args.rss,
                        f"{p50:.2f}", f"{p95:.2f}", f"{p99:.2f}", f"{jitter:.2f}",
                        int(slo_ttft_ok), int(slo_itl_ok),
                        f"{power_w:.1f}" if power_w is not None else "",
                        f"{tps_per_w:.2f}" if tps_per_w is not None else "",
                        f"{mj_per_mtok:.2f}" if mj_per_mtok is not None else ""])
    if slo_total > 0:
        pct_ok = (slo_pass / slo_total) * 100.0
        print(
            f"[{args.label}] SLO compliance: {slo_pass}/{slo_total} runs ({pct_ok:.1f}%) "
            f"met TTFT<={args.slo_ttft_ms:.1f}ms & ITL_p99<={args.slo_itl_p99_ms:.1f}ms"
        )


if __name__ == "__main__":
    main()
