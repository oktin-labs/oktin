#!/usr/bin/env python3
"""Apples-to-apples head-to-head benchmark for Oktin, Ollama, llama-server, and KoboldCpp.

Every engine is measured identically from the client side:
- same model family, same chat prompt, greedy decoding (temperature 0),
  same context (default 2048), same output cap (default 256 tokens);
- TTFT = time from request send to first streamed content token;
- decode tok/s = (tokens - 1) / (t_last_token - t_first_token);
- one warm-up request is discarded (its TTFT is recorded as first-request/cold TTFT),
  then N measured runs are reported with median, range, ITL p50/p95/p99, jitter,
  mean GPU power during decode, energy efficiency (tok/s/W, MJ/Mtok), and SLO status.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request

DEFAULT_PROMPT = (
    "Explain Rust ownership, borrowing and lifetimes in detail, "
    "with short code examples for each concept."
)
DEFAULT_MAX_TOKENS = 256
DEFAULT_CTX = 2048

PROFILES = {
    "default": {"ctx": 2048, "max_tokens": 256, "runs": 3, "slo_ttft_ms": 100.0, "slo_itl_p99_ms": 20.0},
    "t4": {"ctx": 4096, "max_tokens": 256, "runs": 5, "slo_ttft_ms": 120.0, "slo_itl_p99_ms": 25.0},
    "mi300x": {"ctx": 8192, "max_tokens": 512, "runs": 5, "slo_ttft_ms": 80.0, "slo_itl_p99_ms": 15.0},
    "sbc": {"ctx": 1024, "max_tokens": 128, "runs": 3, "slo_ttft_ms": 500.0, "slo_itl_p99_ms": 150.0},
}


def get_git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


class GpuPowerSampler:
    """Samples GPU power.draw continuously in the background during a decode run."""

    def __init__(self, interval_s=0.15):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=1,
                    text=True,
                ).strip()
                if out:
                    self.samples.append(float(out.splitlines()[0].strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_mean_w(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if not self.samples:
            return None
        return sum(self.samples) / len(self.samples)


def stream_openai(url, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    times = []
    chunks = []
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
                if len(chunks) < 24:
                    chunks.append(content)
                if len(times) >= max_tokens:
                    break
    return t0, times, "".join(chunks)


def stream_ollama(url, model, num_gpu, threads, prompt, max_tokens, ctx):
    options = {"temperature": 0, "num_ctx": ctx, "num_predict": max_tokens}
    if num_gpu is not None:
        options["num_gpu"] = num_gpu
    if threads:
        options["num_thread"] = threads
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "options": options,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    times = []
    chunks = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            obj = json.loads(raw)
            if obj.get("done"):
                break
            content = (obj.get("message") or {}).get("content")
            if content:
                times.append(time.perf_counter())
                if len(chunks) < 24:
                    chunks.append(content)
                if len(times) >= max_tokens:
                    break
    return t0, times, "".join(chunks)


def measure(args):
    if args.engine == "ollama":
        return stream_ollama(
            args.url, args.model, args.num_gpu, args.threads,
            args.prompt, args.max_tokens, args.ctx,
        )
    return stream_openai(args.url, args.model, args.prompt, args.max_tokens)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["oktin", "ollama", "llama", "koboldcpp"], required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="qwen2.5-coder-1.5b")
    p.add_argument("--label", required=True)
    p.add_argument("--device", required=True, help="cpu | gpu | hybrid")
    p.add_argument("--quant", required=True)
    p.add_argument("--num-gpu", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--vram", default="")
    p.add_argument("--rss", default="")
    p.add_argument("--slo-ttft-ms", type=float, default=100.0)
    p.add_argument("--slo-itl-p99-ms", type=float, default=20.0)
    p.add_argument("--profile", choices=sorted(PROFILES.keys()), default="default", help="Hardware benchmark profile preset")
    p.add_argument("--json-out", default="", help="Optional path to write structured JSON summary receipt")
    p.add_argument("--out", default="/tmp/oktin_h2h_raw.csv")
    args = p.parse_args()

    prof = PROFILES[args.profile]
    if args.ctx == DEFAULT_CTX and args.profile != "default":
        args.ctx = prof["ctx"]
    if args.max_tokens == DEFAULT_MAX_TOKENS and args.profile != "default":
        args.max_tokens = prof["max_tokens"]
    if args.runs == 3 and args.profile != "default":
        args.runs = prof["runs"]
    if args.slo_ttft_ms == 100.0 and args.profile != "default":
        args.slo_ttft_ms = prof["slo_ttft_ms"]
    if args.slo_itl_p99_ms == 20.0 and args.profile != "default":
        args.slo_itl_p99_ms = prof["slo_itl_p99_ms"]

    git_sha = get_git_sha()
    warm_t0, warm_times, warm_preview = measure(args)
    cold_ttft = (warm_times[0] - warm_t0) * 1000 if warm_times else float("nan")
    preview = " ".join(warm_preview.split())[:72]
    print(f"[{args.label}] warm-up: {len(warm_times)} tok, first-request TTFT {cold_ttft:.1f} ms | '{preview}'")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    new_file = not os.path.exists(args.out)

    slo_pass = 0
    slo_total = 0
    tps_list, ttft_list, jitter_list, pwr_list = [], [], [], []
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow([
                "git_sha", "label", "engine", "device", "quant", "run", "tokens", "ttft_ms",
                "decode_tps", "first_request_ttft_ms", "vram_mib", "rss_mb",
                "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "jitter_p99_p50",
                "slo_ttft_ok", "slo_itl_ok", "mean_power_w", "tok_per_s_per_w", "mj_per_mtok",
            ])
        for run in range(1, args.runs + 1):
            sampler = GpuPowerSampler()
            sampler.start()
            t0, times, _ = measure(args)
            power_w = sampler.stop_mean_w()
            if len(times) < 2:
                print(f"[{args.label}] run {run}: too few tokens ({len(times)})")
                continue
            ttft = (times[0] - t0) * 1000
            tps = (len(times) - 1) / (times[-1] - times[0])
            deltas = sorted((times[i] - times[i - 1]) * 1000 for i in range(1, len(times)))

            def pct(q):
                idx = min(len(deltas) - 1, max(0, int(round((q / 100.0) * (len(deltas) - 1)))))
                return deltas[idx]

            p50, p95, p99 = pct(50), pct(95), pct(99)
            jitter = (p99 / p50) if p50 > 0 else float("nan")
            slo_ttft_ok = ttft <= args.slo_ttft_ms
            slo_itl_ok = p99 <= args.slo_itl_p99_ms
            slo_total += 1
            if slo_ttft_ok and slo_itl_ok:
                slo_pass += 1
            tps_list.append(tps)
            ttft_list.append(ttft)
            jitter_list.append(jitter)
            if power_w is not None:
                pwr_list.append(power_w)
            tps_per_w = (tps / power_w) if (power_w and power_w > 0) else None
            mj_per_mtok = (power_w / tps) if (power_w and tps > 0) else None
            pwr_str = (
                f", {power_w:.1f}W avg ({tps_per_w:.2f} tok/s/W, {mj_per_mtok:.2f} MJ/Mtok)"
                if power_w is not None and tps_per_w is not None and mj_per_mtok is not None
                else ""
            )
            print(
                f"[{args.label}] run {run}: {len(times)} tok, TTFT {ttft:.1f} ms, "
                f"decode {tps:.2f} tok/s, ITL p50/p95/p99 {p50:.2f}/{p95:.2f}/{p99:.2f} ms "
                f"(jitter {jitter:.2f}x, SLO {'PASS' if (slo_ttft_ok and slo_itl_ok) else 'FAIL'}{pwr_str})"
            )
            w.writerow([
                git_sha, args.label, args.engine, args.device, args.quant, run, len(times),
                f"{ttft:.1f}", f"{tps:.2f}", f"{cold_ttft:.1f}", args.vram, args.rss,
                f"{p50:.2f}", f"{p95:.2f}", f"{p99:.2f}", f"{jitter:.2f}",
                int(slo_ttft_ok), int(slo_itl_ok),
                f"{power_w:.1f}" if power_w is not None else "",
                f"{tps_per_w:.2f}" if tps_per_w is not None else "",
                f"{mj_per_mtok:.2f}" if mj_per_mtok is not None else "",
            ])
    if tps_list:
        med_tps = statistics.median(tps_list)
        med_ttft = statistics.median(ttft_list)
        med_jit = statistics.median(jitter_list)
        pwr_med = f"{statistics.median(pwr_list):.1f}W" if pwr_list else "n/a"
        pct_ok = (slo_pass / slo_total) * 100.0 if slo_total else 0.0
        print(
            f"[{args.label}] SUMMARY (sha={git_sha}, profile={args.profile}): median {med_tps:.2f} tok/s "
            f"(range {min(tps_list):.2f}-{max(tps_list):.2f}), cold {cold_ttft:.1f} ms, "
            f"warm TTFT {med_ttft:.1f} ms, jitter {med_jit:.2f}x, avg_pwr {pwr_med}, "
            f"SLO {slo_pass}/{slo_total} ({pct_ok:.1f}%)"
        )
        if args.json_out:
            summary = {
                "git_sha": git_sha,
                "profile": args.profile,
                "label": args.label,
                "engine": args.engine,
                "device": args.device,
                "quant": args.quant,
                "ctx": args.ctx,
                "max_tokens": args.max_tokens,
                "runs": len(tps_list),
                "median_decode_tps": round(med_tps, 2),
                "min_decode_tps": round(min(tps_list), 2),
                "max_decode_tps": round(max(tps_list), 2),
                "cold_ttft_ms": round(cold_ttft, 2),
                "warm_ttft_ms": round(med_ttft, 2),
                "median_jitter_p99_p50": round(med_jit, 2),
                "slo_pass": slo_pass,
                "slo_total": slo_total,
            }
            jdir = os.path.dirname(args.json_out)
            if jdir:
                os.makedirs(jdir, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as jf:
                json.dump(summary, jf, indent=2)


if __name__ == "__main__":
    main()
