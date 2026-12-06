"""Experiment: Token-Flip Losslessness (Section 6.5) & Chain Verification Cost Anatomy.

Part 1 — Token-Flip & Batch-Invariance Experiment (M=1 decode vs. M=K+1 chain verify):
    Directly reproduces the two non-losslessness causes from dynamic quantization on CPUs:
      (a) Per-pass dynamic activation quantization in LM head (1 scale across all M tokens)
      (b) Divergent M=1 vs. M>1 kernel reduction paths (different accumulation order/rounding)
    and proves that our weight-stationary C++ AVX2 Bit-Serial LUT kernel achieves EXACT
    0.0 bitwise logit difference (0 token flips!) between M=1 decode and M=K+1 verification.

Part 2 — Chain Verification Latency Anatomy (Same Kernel, M=1 vs. M=2..8):
    Isolates why verifying M = K + 1 tokens takes longer than decoding 1 token on CPU even
    with the exact same kernel:
      - LUT / activation prep overhead (scales O(M))
      - Weight streaming passes: ceil(M / MB) passes with MB=4 register blocking
      - SIMD compute instructions (scale O(M)): hidden when DRAM-bound, exposed when compute-bound!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from kernels.cpu_lut import (
    CPULutLinear,
    build_cpu_lut_lib,
    get_cpu_lut_isa,
    set_cpu_num_threads,
)


def _median_ms(fn, warmup: int = 4, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples))


def _quantize_w4_symmetric(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric 4-bit weight quantization for W4A8 simulation."""
    s_w = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    q_w = torch.round(w / s_w).clamp(-7, 7)
    return q_w, s_w  # [N, K], [N, 1]


def _w4a8_per_pass_linear(x: torch.Tensor, q_w: torch.Tensor, s_w: torch.Tensor) -> torch.Tensor:
    """Cause 1 (Section 6.5): ONE dynamic activation scale shared across all M tokens in the pass."""
    s_x = x.abs().amax().clamp(min=1e-8) / 127.0  # scalar across entire [M, K] pass!
    q_x = torch.round(x / s_x).clamp(-127, 127)
    return (q_x @ q_w.t()) * (s_x * s_w.t())


def _w4a8_per_token_linear(
    x: torch.Tensor,
    q_w: torch.Tensor,
    s_w: torch.Tensor,
    split_k_different_for_m_gt_1: bool = False,
) -> torch.Tensor:
    """Per-token dynamic activation scale; optionally simulates M=1 vs M>1 kernel divergence."""
    s_x = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # [M, 1]
    q_x = torch.round(x / s_x).clamp(-127, 127)
    if split_k_different_for_m_gt_1 and x.shape[0] > 1:
        # Simulate MatMulNBits using a different K-tiling + FP16 intermediate scale accumulation for M>1
        k = x.shape[1]
        half = k // 2
        p1 = ((q_x[:, :half] @ q_w[:, :half].t()).to(torch.float16).float())
        p2 = ((q_x[:, half:] @ q_w[:, half:].t()).to(torch.float16).float())
        return (p1 + p2) * (s_x * s_w.t())
    return (q_x @ q_w.t()) * (s_x * s_w.t())


def run_token_flip_experiment(
    num_prompts: int = 80,
    gen_len: int = 32,
    chain_m: int = 5,
    hidden_size: int = 512,
    vocab_size: int = 2048,
    group_size: int = 64,
) -> Dict:
    """Compare single-token (M=1) vs. chain-verified (M=K+1) logits & greedy argmax token flips.

    Constructs realistic hidden states where occasional later tokens in the draft chain have
    mild activation magnitude variation (e.g., 2.5x outlier token — common in transformer residuals),
    and measures:
      1. Max absolute logit difference |logit(M=1) - logit(M=5)| on token 0
      2. Per-step greedy argmax flip rate
      3. Prompt-level divergence rate (% of 32-token sequences that diverge at >=1 position!)
    """
    torch.manual_seed(2026)
    w_lm = torch.randn((vocab_size, hidden_size), dtype=torch.float32) * (1.0 / np.sqrt(hidden_size))
    q_w, s_w = _quantize_w4_symmetric(w_lm)
    lut4_runner, _ = CPULutLinear.from_float(w_lm, nbits=4, group_size=group_size)
    lut2_runner, _ = CPULutLinear.from_float(w_lm, nbits=2, group_size=group_size)

    methods = {
        "FP32 Reference": lambda x: F.linear(x, w_lm),
        "W4A8 Per-Pass Scale\n(Sec. 6.5 Cause 1)": lambda x: _w4a8_per_pass_linear(x, q_w, s_w),
        "W4A8 Per-Token +\nM=1 vs M>1 Kernel Diff": lambda x: _w4a8_per_token_linear(
            x, q_w, s_w, split_k_different_for_m_gt_1=True
        ),
        "W4A8 Per-Token +\nSame Kernel": lambda x: _w4a8_per_token_linear(
            x, q_w, s_w, split_k_different_for_m_gt_1=False
        ),
        "Our C++ AVX2 LUT (4-bit)\n(Per-Token + Same Order)": lambda x: lut4_runner(x),
        "Our C++ AVX2 LUT (2-bit)\n(Per-Token + Same Order)": lambda x: lut2_runner(x),
    }

    stats = {
        name: {
            "max_abs_diff": 0.0,
            "mean_abs_diff": [],
            "token_flips": 0,
            "total_steps": 0,
            "diverged_prompts": 0,
            "near_tie_flips": 0,
            "near_tie_total": 0,
        }
        for name in methods
    }

    # Test across num_prompts sequences, each of length gen_len
    for _ in range(num_prompts):
        prompt_diverged = {name: False for name in methods}
        for _step in range(gen_len):
            # Token 0 = target token under test; tokens 1..chain_m-1 = drafted chain companions
            x_chain = torch.randn((chain_m, hidden_size), dtype=torch.float32)
            # Realistic LLM residual outlier on one companion token in the verification pass
            x_chain[1:, 0] *= 2.5
            x_single = x_chain[:1].contiguous()

            for name, fn in methods.items():
                logits_m1 = fn(x_single)[0]      # Processed alone (vanilla decode)
                logits_mk = fn(x_chain)[0]       # Same token 0 processed inside chain verification!

                diff = (logits_m1 - logits_mk).abs()
                max_d = float(diff.max().item())
                mean_d = float(diff.mean().item())

                st = stats[name]
                st["max_abs_diff"] = max(st["max_abs_diff"], max_d)
                st["mean_abs_diff"].append(mean_d)
                st["total_steps"] += 1

                # Check top-1 vs top-2 margin (near-tie detection)
                top2 = torch.topk(logits_m1, k=2)
                margin = float((top2.values[0] - top2.values[1]).item())
                is_near_tie = margin < 0.05
                if is_near_tie:
                    st["near_tie_total"] += 1

                tok_m1 = int(torch.argmax(logits_m1).item())
                tok_mk = int(torch.argmax(logits_mk).item())
                if tok_m1 != tok_mk:
                    st["token_flips"] += 1
                    prompt_diverged[name] = True
                    if is_near_tie:
                        st["near_tie_flips"] += 1

        for name in methods:
            if prompt_diverged[name]:
                stats[name]["diverged_prompts"] += 1

    summary = []
    for name, st in stats.items():
        summary.append(
            {
                "method": name,
                "max_logit_diff": st["max_abs_diff"],
                "mean_logit_diff": float(np.mean(st["mean_abs_diff"])),
                "token_flip_pct": 100.0 * st["token_flips"] / st["total_steps"],
                "near_tie_flip_pct": (
                    100.0 * st["near_tie_flips"] / max(1, st["near_tie_total"])
                ),
                "prompt_diverge_pct": 100.0 * st["diverged_prompts"] / num_prompts,
            }
        )
    return {
        "num_prompts": num_prompts,
        "gen_len": gen_len,
        "chain_m": chain_m,
        "rows": summary,
    }


def run_verification_cost_anatomy(
    n: int = 6144,
    k: int = 2048,
    group_size: int = 64,
    m_list: List[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    threads: int = 4,
    iters: int = 25,
) -> Dict:
    """Measure M=1..8 with the SAME kernel to expose weight passes (MB=4), amortized cost, and compute bound."""
    set_cpu_num_threads(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(7)

    w = torch.randn((n, k), dtype=torch.float32) * 0.04
    lut4, _ = CPULutLinear.from_float(w, nbits=4, group_size=group_size)
    lut2, _ = CPULutLinear.from_float(w, nbits=2, group_size=group_size)

    # Flush buffer (64 MB) to prevent L3 residency artifacts
    flush_buf = np.zeros(64 * 1024 * 1024, dtype=np.uint8)

    def _cold_median_ms(fn, n_iters: int) -> float:
        for _ in range(3):
            fn()
        samples = []
        for _ in range(n_iters):
            flush_buf[::64] += 1
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(samples))

    rows = []
    t_fp32_1 = t_4b_1 = t_2b_1 = None

    for m in m_list:
        x_np = np.random.randn(m, k).astype(np.float32)
        x_t = torch.from_numpy(x_np)

        t_fp32 = _median_ms(lambda: F.linear(x_t, w), iters=max(10, iters // 2))
        t_4b_hot = _median_ms(lambda: lut4.forward_numpy(x_np), iters=iters)
        t_4b_cold = _cold_median_ms(lambda: lut4.forward_numpy(x_np), n_iters=max(10, iters // 2))
        t_2b_hot = _median_ms(lambda: lut2.forward_numpy(x_np), iters=iters)
        t_2b_cold = _cold_median_ms(lambda: lut2.forward_numpy(x_np), n_iters=max(10, iters // 2))

        if t_fp32_1 is None:
            t_fp32_1, t_4b_1, t_2b_1 = t_fp32, t_4b_cold, t_2b_cold

        weight_passes = int(np.ceil(m / 4.0))  # MB = 4 micro-batching in cpu_lut_2bit.cpp
        rows.append(
            {
                "M": m,
                "weight_passes": weight_passes,
                "fp32_ms": round(t_fp32, 4),
                "fp32_ratio": round(t_fp32 / t_fp32_1, 3),
                "lut4_hot_ms": round(t_4b_hot, 4),
                "lut4_cold_ms": round(t_4b_cold, 4),
                "lut4_cold_ratio": round(t_4b_cold / t_4b_1, 3),
                "lut4_ms_per_tok": round(t_4b_cold / m, 4),
                "lut2_hot_ms": round(t_2b_hot, 4),
                "lut2_cold_ms": round(t_2b_cold, 4),
                "lut2_cold_ratio": round(t_2b_cold / t_2b_1, 3),
                "lut2_ms_per_tok": round(t_2b_cold / m, 4),
            }
        )

    return {
        "shape": [n, k],
        "threads": threads,
        "group_size": group_size,
        "rows": rows,
    }


def _plot_experiment(flips: Dict, anatomy: Dict, isa: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))

    # (A) Max Logit Difference |logit(M=1) - logit(M=5)| (Log scale, showing exact 0.0!)
    ax = axes[0, 0]
    frows = flips["rows"]
    labels = [r["method"] for r in frows]
    y = np.arange(len(frows))
    diffs = [max(r["max_logit_diff"], 1e-9) for r in frows]
    colors = ["tab:blue", "tab:red", "tab:orange", "tab:green", "tab:green", "tab:green"]
    bars = ax.barh(y, diffs, color=colors, alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(5e-10, max(diffs) * 5)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Max |logit(M=1) - logit(M=5)|  (log scale; 0.0 shown at left edge)")
    ax.set_title("(A) Batch-Invariance Error: Single Token vs. Chain Verify")
    ax.grid(True, axis="x", alpha=0.3)
    for bar, r in zip(bars, frows):
        txt = "0.0 (EXACT BITWISE)" if r["max_logit_diff"] == 0.0 else f"{r['max_logit_diff']:.2e}"
        ax.text(max(r["max_logit_diff"], 1e-9) * 1.25, bar.get_y() + bar.get_height() / 2, txt,
                va="center", fontsize=8, fontweight="bold" if r["max_logit_diff"] == 0.0 else "normal")

    # (B) Prompt Divergence % (Reproducing Section 6.5!)
    ax = axes[0, 1]
    div_pct = [r["prompt_diverge_pct"] for r in frows]
    flip_pct = [r["token_flip_pct"] for r in frows]
    ax.barh(y - 0.18, div_pct, height=0.35, label=f"Prompts Diverging (>=1 flip in {flips['gen_len']} toks)", color="tab:red", alpha=0.8)
    ax.barh(y + 0.18, flip_pct, height=0.35, label="Single-Step Token Flip Rate (%)", color="tab:purple", alpha=0.8)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Divergence / Flip Rate (%) — lower is better (0% = lossless)")
    ax.set_title("(B) Reproducing Sec. 6.5: Token Flips & Sequence Divergence")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    # (C) Why Verification Costs More Time With the SAME Kernel (M=1..8, MB=4 step!)
    ax = axes[1, 0]
    arows = anatomy["rows"]
    ms = [r["M"] for r in arows]
    ax.plot(ms, [r["lut4_cold_ms"] for r in arows], "o-", linewidth=2.2, label="4-bit LUT (Cold DRAM — 28L behavior)")
    ax.plot(ms, [r["lut4_hot_ms"] for r in arows], "o--", linewidth=1.8, label="4-bit LUT (L3-Hot — pure SIMD compute)")
    ax.plot(ms, [r["lut2_cold_ms"] for r in arows], "s-", linewidth=2.2, label="2-bit LUT (Cold DRAM)")
    ax.axvline(4.5, color="gray", linestyle=":", linewidth=1.6, label="MB=4 Boundary (1 -> 2 Weight Passes)")
    ax.set_xticks(ms)
    ax.set_xlabel("Chain Verification Length M = K + 1")
    ax.set_ylabel("Total Kernel Latency (ms)")
    ax.set_title(f"(C) Same Kernel, M=1..8 ({isa}, {anatomy['threads']}T): Cold DRAM vs. L3-Hot Compute")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (D) Amortized Cost Per Verified Token (ms / token)
    ax = axes[1, 1]
    ax.plot(ms, [r["lut4_ms_per_tok"] for r in arows], "o-", linewidth=2.2, label="4-bit LUT Cold DRAM (ms / token)")
    ax.plot(ms, [r["lut2_ms_per_tok"] for r in arows], "s-", linewidth=2.2, label="2-bit LUT Cold DRAM (ms / token)")
    ax.plot(ms, [r["lut4_hot_ms"] / r["M"] for r in arows], "o--", linewidth=1.8, label="4-bit LUT L3-Hot Compute Floor (ms / token)")
    ax.axvline(4.5, color="gray", linestyle=":", linewidth=1.6, label="MB=4 Boundary (Weight Re-read Step)")
    ax.set_xticks(ms)
    ax.set_xlabel("Chain Verification Length M = K + 1")
    ax.set_ylabel("Amortized Latency per Token  T(M) / M  (ms)")
    ax.set_title("(D) DRAM Amortization vs. SIMD Compute Floor per Token")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Chain Verification Anatomy: Token-Flip Losslessness & Latency Scaling ({isa})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / "verification_anatomy_and_flips.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run token-flip losslessness & verification anatomy experiment.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    build_cpu_lut_lib()
    isa = get_cpu_lut_isa()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [Part 1] Token-Flip & Batch-Invariance Experiment (M=1 vs M=5 Chain Verify) ===")
    flips = run_token_flip_experiment()
    for r in flips["rows"]:
        name = r["method"].replace("\n", " ")
        print(
            f"  {name:46s} | max_diff={r['max_logit_diff']:.3e} | "
            f"step_flip={r['token_flip_pct']:5.2f}% | prompt_diverge={r['prompt_diverge_pct']:5.1f}%"
        )

    print(f"\n=== [Part 2] Same-Kernel Chain Verification Cost Anatomy (M=1..8, {args.threads}T, {isa}) ===")
    anatomy = run_verification_cost_anatomy(threads=args.threads)
    for r in anatomy["rows"]:
        print(
            f"  M={r['M']} (passes={r['weight_passes']}) | 4b Cold: {r['lut4_cold_ms']:6.3f} ms "
            f"(ratio={r['lut4_cold_ratio']:.2f}x, {r['lut4_ms_per_tok']:.3f} ms/tok) | "
            f"4b L3-Hot (compute): {r['lut4_hot_ms']:6.3f} ms | "
            f"2b Cold: {r['lut2_cold_ms']:6.3f} ms ({r['lut2_cold_ratio']:.2f}x)"
        )

    payload = {"isa": isa, "token_flips": flips, "verification_anatomy": anatomy}
    (out_dir / "verification_anatomy_and_flips.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_experiment(flips, anatomy, isa, out_dir)
    print(f"\nSaved plot to {out_dir / 'verification_anatomy_and_flips.png'}")


if __name__ == "__main__":
    main()
