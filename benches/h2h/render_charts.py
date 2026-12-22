#!/usr/bin/env python3
"""Generates clean, neutral engineering SVG leaderboard charts from measured benchmark data."""

import html
import os

os.makedirs("assets", exist_ok=True)

COLORS = {
    "Oktin v0.1.0": "#38bdf8",
    "llama-server b13562": "#a78bfa",
    "Ollama 0.32.5": "#f59e0b",
    "KoboldCpp 1.126.2": "#64748b",
    "Direct Socket (UDS)": "#38bdf8",
    "HTTP API (oktin-edge)": "#34d399",
    "Native CLI (oktin run)": "#94a3b8",
}


def render_leaderboard_svg(path, title, subtitle, groups, footer):
    """
    groups: list of (section_title, unit, lower_is_better, [(label, value, note), ...])
    """
    e = html.escape
    width = 960
    pad_x = 28
    header_h = 74
    row_h = 30
    sec_header_h = 32
    sec_gap = 20
    footer_h = 44

    height = header_h + footer_h
    for _, _, _, rows in groups:
        height += sec_header_h + len(rows) * row_h + sec_gap

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="{e(title)}">',
        "<style>",
        "  .bg { fill: #0d1117; stroke: #30363d; stroke-width: 1; }",
        "  .title { font: 600 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #f0f6fc; }",
        "  .sub { font: 400 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #8b949e; }",
        "  .sec { font: 600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #c9d1d9; letter-spacing: 0.3px; }",
        "  .lbl { font: 500 12.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #e6edf3; }",
        "  .val { font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #f0f6fc; }",
        "  .note { font: 400 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #8b949e; }",
        "  .track { fill: #161b22; }",
        "  .rule { stroke: #21262d; stroke-width: 1; }",
        "  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #8b949e; }",
        "</style>",
        f'<rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10"/>',
        f'<text class="title" x="{pad_x}" y="34">{e(title)}</text>',
        f'<text class="sub" x="{pad_x}" y="54">{e(subtitle)}</text>',
        f'<line class="rule" x1="{pad_x}" y1="68" x2="{width - pad_x}" y2="68"/>',
    ]

    y = header_h + 12
    label_w = 190
    bar_x = pad_x + label_w
    bar_max_w = 400
    val_x = bar_x + bar_max_w + 16

    for sec_title, unit, lower_better, rows in groups:
        hint = "lower is better" if lower_better else "higher is better"
        out.append(f'<text class="sec" x="{pad_x}" y="{y + 14}">{e(sec_title)}  <tspan class="note">({e(unit)}, {hint})</tspan></text>')
        y += sec_header_h

        max_v = max(v for _, v, _ in rows) or 1.0
        best_v = min(v for _, v, _ in rows) if lower_better else max(v for _, v, _ in rows)

        for label, val, note in rows:
            color = COLORS.get(label, "#94a3b8")
            w = max(4.0, (val / max_v) * bar_max_w)
            is_best = abs(val - best_v) < 1e-6
            out.append(f'<text class="lbl" x="{pad_x}" y="{y + 15}">{e(label)}</text>')
            out.append(f'<rect class="track" x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="16" rx="4"/>')
            out.append(f'<rect fill="{color}" fill-opacity="{0.95 if is_best else 0.72}" x="{bar_x}" y="{y + 3}" width="{w:.1f}" height="16" rx="4"/>')
            val_str = f"{val:.2f} {unit}" if unit == "tok/s" else f"{val:.1f} {unit}"
            note_part = f'  <tspan class="note">{e(note)}</tspan>' if note else ""
            out.append(f'<text class="val" x="{val_x}" y="{y + 15}">{e(val_str)}{note_part}</text>')
            y += row_h

        y += sec_gap

    out.append(f'<line class="rule" x1="{pad_x}" y1="{height - footer_h + 4}" x2="{width - pad_x}" y2="{height - footer_h + 4}"/>')
    out.append(f'<text class="foot" x="{pad_x}" y="{height - 16}">{e(footer)}</text>')
    out.append("</svg>")

    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"Wrote {path} ({width}x{height})")


if __name__ == "__main__":
    render_leaderboard_svg(
        "assets/leaderboard-1.5b.svg",
        "Local Inference Leaderboard — Qwen2.5-Coder-1.5B-Instruct (ctx=2048, temp=0)",
        "Median of 3 warm runs (256 tok) · Oktin: SafeTensors Q4_G64 (DP4A + VNNI) · Competitors: identical GGUF Q4_K_M blob",
        [
            ("GPU Full Offload (28/0 layers)", "tok/s", False, [
                ("Oktin v0.1.0", 162.07, "1046 MiB VRAM · +12.4% vs llama"),
                ("llama-server b13562", 144.21, "1156 MiB VRAM"),
                ("Ollama 0.32.5", 112.62, "GGUF Q4_K_M"),
                ("KoboldCpp 1.126.2", 49.08, "1910 MiB VRAM"),
            ]),
            ("Hybrid Split (18 GPU / 10 CPU layers)", "tok/s", False, [
                ("Oktin v0.1.0", 50.86, "746 MiB VRAM · +18.0% vs llama"),
                ("llama-server b13562", 43.09, "840 MiB VRAM"),
                ("Ollama 0.32.5", 39.62, "GGUF Q4_K_M"),
                ("KoboldCpp 1.126.2", 38.12, "1580 MiB VRAM"),
            ]),
            ("CPU Only (6 physical cores, 0 GPU)", "tok/s", False, [
                ("Oktin v0.1.0", 20.01, "AVX-512 VNNI · 96% DDR4 ceiling"),
                ("llama-server b13562", 19.06, "GGUF Q4_K_M"),
                ("Ollama 0.32.5", 18.12, "GGUF Q4_K_M"),
                ("KoboldCpp 1.126.2", 17.05, "GGUF Q4_K_M"),
            ]),
            ("GPU Warm TTFT (HTTP API — lower is better)", "ms", True, [
                ("Oktin v0.1.0", 6.4, "2.38x faster than llama-server"),
                ("llama-server b13562", 15.2, "HTTP API"),
                ("Ollama 0.32.5", 174.6, "HTTP API"),
                ("KoboldCpp 1.126.2", 523.9, "HTTP API"),
            ]),
        ],
        "Host: Pop!_OS Linux x86_64 · i5-11400H (6c/12t, 18.3 GB/s DDR4) · RTX 3050 Mobile 4 GB · benches/h2h/run_h2h.py",
    )

    render_leaderboard_svg(
        "assets/leaderboard-3b.svg",
        "Local Inference Leaderboard — Qwen2.5-3B-Instruct (3.09B, 36L, ctx=2048, temp=0)",
        "Median of 3 warm runs (256 tok, GPU full offload) · Oktin: sharded SafeTensors Q4_G64 (DP4A) · Competitors: identical GGUF Q4_K_M blob",
        [
            ("GPU Full Offload Decode (36/0 layers)", "tok/s", False, [
                ("Oktin v0.1.0", 90.20, "+16.9% vs llama · 154 GB/s GDDR6"),
                ("llama-server b13562", 77.19, "range 76.75-77.83"),
                ("Ollama 0.32.5", 60.21, "range 58.80-62.38"),
                ("KoboldCpp 1.126.2", 43.53, "range 42.64-45.08"),
            ]),
            ("GPU Warm TTFT (HTTP API — lower is better)", "ms", True, [
                ("Oktin v0.1.0", 11.1, "2.91x faster than llama-server"),
                ("llama-server b13562", 32.3, "HTTP API"),
                ("Ollama 0.32.5", 210.4, "HTTP API"),
                ("KoboldCpp 1.126.2", 522.6, "HTTP API"),
            ]),
            ("Active GPU Memory Footprint (lower is better)", "MiB", True, [
                ("Oktin v0.1.0", 1868.0, "1828 MiB w/ k8v4 · 298 MB RSS"),
                ("llama-server b13562", 2519.0, "+651 MiB vs Oktin"),
                ("KoboldCpp 1.126.2", 2757.0, "+889 MiB vs Oktin"),
            ]),
        ],
        "Host: Pop!_OS Linux x86_64 · RTX 3050 Mobile 4 GB · VRAM measured via nvidia-smi under identical desktop baseline",
    )

    render_leaderboard_svg(
        "assets/transport-comparison.svg",
        "Oktin Transport Overhead — Direct Socket vs HTTP API vs Native CLI",
        "Median of 3 warm runs (Qwen2.5-Coder-1.5B GPU Q4_G64, warm daemon with fast-path UDS connect)",
        [
            ("Time To First Token (lower is better)", "ms", True, [
                ("HTTP API (oktin-edge)", 6.4, "256 tok prompt"),
                ("Direct Socket (UDS)", 6.5, "oktin.sock"),
                ("Native CLI (oktin run)", 8.0, "down from 128.2 ms (-93.8%)"),
            ]),
            ("End-to-End Short Prompt Completion (lower is better)", "ms", True, [
                ("Native CLI (oktin run)", 202.2, "fast-path UDS, zero GPU probe"),
                ("HTTP API (oktin-edge)", 333.5, "53 tok @ 159.2 tok/s"),
                ("Direct Socket (UDS)", 335.9, "53 tok @ 157.9 tok/s"),
            ]),
        ],
        "All three paths hit the same warm Oktin daemon · Native CLI skips nvidia-smi probe when oktin.sock is already online",
    )
