"""Thesis-Aligned CPU Evaluation: Thread Scaling (1/2/4), Batch Size 1, FP32 vs. 4-Bit Target.

Matches an edge-CPU speculative decoding thesis setup:
  - Batch size = 1 (single-user autoregressive generation)
  - Thread sweep: 1, 2, 4 threads (mimicking weak -> mid -> strong edge CPUs)
  - Cold-DRAM L3 cache flush between target layer measurements so 1-layer benchmarks
    reflect real 28-layer cold-DRAM traffic (avoiding server L3-cache artifacts)
  - Compares BOTH:
      1) FP32 Target Model + Mixed-Precision 2-bit/4-bit EAGLE-3 Draft
      2) Quantized 4-bit Target Model + Mixed-Precision 2-bit/4-bit EAGLE-3 Draft
  - Sweeps draft length K = 1..6 at realistic acceptance rate (default alpha = 0.55)
    to find the true hardware optimal K* and end-to-end speedup per CPU tier.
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


def expected_accepted_tokens(k: int, alpha: float) -> float:
    """E[tau] for chain draft length K and per-token acceptance probability alpha."""
    if abs(1.0 - alpha) < 1e-6:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def _median_ms(fn, flush_buf: np.ndarray | None = None, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        if flush_buf is not None:
            # Touch a large buffer (> typical per-core/shared L3 slice) to force cold-DRAM reads
            flush_buf[::64] += 1
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples))


def run_thread_sweep(
    threads_list: List[int] = (1, 2, 4),
    alpha: float = 0.55,
    draft_lengths: List[int] = (1, 2, 3, 4, 5, 6),
    group_size: int = 64,
    num_target_layers: int = 28,
    flush_mb: int = 64,
    iters: int = 10,
    out_dir: Path = Path("results"),
) -> Dict:
    build_cpu_lut_lib()
    isa = get_cpu_lut_isa()
    torch.manual_seed(42)

    # Pre-allocate cache-flush buffer (cold-DRAM simulation for 28-layer target model)
    flush_buf = np.zeros(flush_mb * 1024 * 1024, dtype=np.uint8) if flush_mb > 0 else None

    # 1. Single-projection shapes (Qwen3-1.7B)
    w_single = torch.randn((6144, 2048), dtype=torch.float32) * 0.04
    single_runners = {
        b: CPULutLinear.from_float(w_single, nbits=b, group_size=group_size)[0]
        for b in (1, 2, 4)
    }

    # 2. One full Qwen3-1.7B transformer layer (target)
    target_shapes = [
        (4096, 2048),   # qkv
        (2048, 2048),   # o
        (12288, 2048),  # gate + up
        (2048, 6144),   # down
    ]
    target_fp32_w = []
    target_4bit_r = []
    for n, k in target_shapes:
        w = torch.randn((n, k), dtype=torch.float32) * 0.04
        target_fp32_w.append((w, k))
        target_4bit_r.append((CPULutLinear.from_float(w, nbits=4, group_size=group_size)[0], k))

    # 3. Complete 1-layer EAGLE-3 draft model (2-bit body + 4-bit 32k reduced lm_head)
    draft_body_shapes = [
        (2048, 4096),   # fc (2H -> H)
        (4096, 2048),   # qkv
        (2048, 2048),   # o
        (12288, 2048),  # gate + up
        (2048, 6144),   # down
    ]
    draft_2bit_r = [
        (CPULutLinear.from_float(torch.randn((n, k)) * 0.04, nbits=2, group_size=group_size)[0], k)
        for n, k in draft_body_shapes
    ]
    v_reduced, v_full = 32768, 151936
    w_lm32 = torch.randn((v_reduced, 2048), dtype=torch.float32) * 0.02
    lm32_4bit_r, _ = CPULutLinear.from_float(w_lm32, nbits=4, group_size=group_size)

    m_values = sorted(set([1] + [k + 1 for k in draft_lengths]))
    xs_np = {
        m: {k: np.random.randn(m, k).astype(np.float32) for k in (2048, 4096, 6144)}
        for m in m_values
    }
    xs_torch = {
        m: {k: torch.from_numpy(xs_np[m][k]) for k in (2048, 4096, 6144)}
        for m in m_values
    }

    results_by_thread = {}

    print(
        f"\n=== Thesis-Aligned CPU Evaluation (ISA={isa}, B=1, alpha={alpha:.2f}, "
        f"cold-DRAM flush={flush_mb} MB) ==="
    )

    for n_threads in threads_list:
        set_cpu_num_threads(n_threads)
        torch.set_num_threads(n_threads)

        # (A) Single-layer M=1 GEMV latency across bit-widths
        single_ms = {
            "fp32": _median_ms(lambda: F.linear(xs_torch[1][2048], w_single), flush_buf=None, iters=iters),
        }
        for b in (1, 2, 4):
            r = single_runners[b]
            single_ms[f"{b}bit"] = _median_ms(
                lambda r=r: r.forward_numpy(xs_np[1][2048]), flush_buf=None, iters=iters
            )

        # (B) Draft 1-step latency at M=1 (2-bit body + 4-bit 32k lm_head)
        t_draft_body = _median_ms(
            lambda: [r.forward_numpy(xs_np[1][k]) for r, k in draft_2bit_r],
            flush_buf=None,
            iters=iters,
        )
        t_draft_lm32_4b = _median_ms(
            lambda: lm32_4bit_r.forward_numpy(xs_np[1][2048]),
            flush_buf=None,
            iters=iters,
        )
        t_draft_total = t_draft_body + t_draft_lm32_4b

        # Target lm_head at M=1 (scaled from 32k -> 152k)
        t_lm32_fp32 = _median_ms(
            lambda: F.linear(xs_torch[1][2048], w_lm32), flush_buf=None, iters=max(6, iters // 2)
        )
        t_target_lm_fp32_m1 = t_lm32_fp32 * (v_full / v_reduced)
        t_target_lm_4bit_m1 = t_draft_lm32_4b * (v_full / v_reduced)

        # (C) Target verification latency vs M=1..K+1 (with cold-DRAM flush for 4-bit target!)
        fp32_verif = {}
        q4_verif = {}
        for m in m_values:
            t_l_fp32 = _median_ms(
                lambda m=m: [F.linear(xs_torch[m][k], w) for w, k in target_fp32_w],
                flush_buf=None,  # FP32 layer is already ~200 MB (> L3)
                iters=max(5, iters // 2),
            )
            t_l_4bit = _median_ms(
                lambda m=m: [r.forward_numpy(xs_np[m][k]) for r, k in target_4bit_r],
                flush_buf=flush_buf,  # Force cold-DRAM reads like a real 28-layer model!
                iters=iters,
            )
            fp32_verif[m] = t_l_fp32
            q4_verif[m] = t_l_4bit

        # Assemble full 28-layer target times T_T(M)
        def full_fp32_target_ms(m: int) -> float:
            ratio = fp32_verif[m] / fp32_verif[1]
            return num_target_layers * fp32_verif[m] + t_target_lm_fp32_m1 * ratio

        def full_4bit_target_ms(m: int) -> float:
            ratio = q4_verif[m] / q4_verif[1]
            return num_target_layers * q4_verif[m] + t_target_lm_4bit_m1 * ratio

        t_fp32_m1 = full_fp32_target_ms(1)
        t_4bit_m1 = full_4bit_target_ms(1)

        k_rows = []
        for k_len in draft_lengths:
            e_tau = expected_accepted_tokens(k_len, alpha)
            t_fp32_v = full_fp32_target_ms(k_len + 1)
            t_4bit_v = full_4bit_target_ms(k_len + 1)

            sp_fp32 = (e_tau * t_fp32_m1) / (k_len * t_draft_total + t_fp32_v)
            sp_4bit = (e_tau * t_4bit_m1) / (k_len * t_draft_total + t_4bit_v)
            k_rows.append(
                {
                    "K": k_len,
                    "E_tau": round(e_tau, 3),
                    "fp32_verif_ratio": round(fp32_verif[k_len + 1] / fp32_verif[1], 3),
                    "q4_verif_ratio": round(q4_verif[k_len + 1] / q4_verif[1], 3),
                    "speedup_fp32_target": round(sp_fp32, 3),
                    "speedup_4bit_target": round(sp_4bit, 3),
                }
            )

        best_fp32 = max(k_rows, key=lambda r: r["speedup_fp32_target"])
        best_4bit = max(k_rows, key=lambda r: r["speedup_4bit_target"])

        results_by_thread[str(n_threads)] = {
            "threads": n_threads,
            "single_layer_m1_ms": {k: round(v, 4) for k, v in single_ms.items()},
            "draft_2b_body_ms": round(t_draft_body, 3),
            "draft_4b_lm32_ms": round(t_draft_lm32_4b, 3),
            "draft_total_ms": round(t_draft_total, 3),
            "fp32_target_m1_ms": round(t_fp32_m1, 2),
            "q4_target_m1_ms": round(t_4bit_m1, 2),
            "fp32_verif_ratios": {str(m): round(fp32_verif[m] / fp32_verif[1], 3) for m in m_values},
            "q4_verif_ratios": {str(m): round(q4_verif[m] / q4_verif[1], 3) for m in m_values},
            "k_sweep": k_rows,
            "optimal_fp32": best_fp32,
            "optimal_4bit": best_4bit,
        }

        print(f"\n  --- Threads = {n_threads} ---")
        print(
            f"  Single 6144x2048 M=1: FP32={single_ms['fp32']:.3f} ms | "
            f"4-bit={single_ms['4bit']:.3f} ms | 2-bit={single_ms['2bit']:.3f} ms | 1-bit={single_ms['1bit']:.3f} ms"
        )
        print(
            f"  Full Draft (2b body + 4b 32k head): {t_draft_total:.2f} ms | "
            f"FP32 Target M=1: {t_fp32_m1:.1f} ms | 4-bit Target M=1 (cold DRAM): {t_4bit_m1:.1f} ms"
        )
        print(
            f"  Optimal K* (alpha={alpha:.2f}): "
            f"FP32 Target -> K*={best_fp32['K']} ({best_fp32['speedup_fp32_target']:.2f}x, E[tau]={best_fp32['E_tau']:.2f}) | "
            f"4-bit Target -> K*={best_4bit['K']} ({best_4bit['speedup_4bit_target']:.2f}x, E[tau]={best_4bit['E_tau']:.2f})"
        )

    payload = {
        "isa": isa,
        "alpha": alpha,
        "batch_size": 1,
        "group_size": group_size,
        "flush_mb": flush_mb,
        "threads": list(threads_list),
        "results": results_by_thread,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_thesis_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_thesis_eval(payload, out_dir)
    print(f"\nSaved plot to {out_dir / 'cpu_threads_and_targets.png'}")
    return payload


def _plot_thesis_eval(data: Dict, out_dir: Path) -> None:
    isa = data["isa"]
    alpha = data["alpha"]
    threads = [str(t) for t in data["threads"]]
    res = data["results"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (A) Single-layer M=1 latency vs threads (1, 2, 4)
    ax = axes[0, 0]
    x = np.arange(len(threads))
    w = 0.2
    for idx, (key, label) in enumerate(
        [("fp32", "PyTorch FP32"), ("4bit", "4-bit LUT"), ("2bit", "2-bit LUT"), ("1bit", "1-bit LUT")]
    ):
        vals = [res[t]["single_layer_m1_ms"][key] for t in threads]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label)
    ax.set_xticks(x, [f"{t} thread{'s' if t != '1' else ''}" for t in threads])
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_yscale("log")
    ax.set_title(f"(A) M=1 GEMV Latency Across CPU Tiers ({isa}, 6144x2048)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (B) Cold-DRAM Verification Cost T(M)/T(1) for FP32 vs 4-bit Target
    ax = axes[0, 1]
    t_mid = threads[-1]
    ms = sorted(int(m) for m in res[t_mid]["fp32_verif_ratios"].keys())
    for t in threads:
        ax.plot(
            ms,
            [res[t]["fp32_verif_ratios"][str(m)] for m in ms],
            "o--",
            linewidth=1.8,
            label=f"FP32 Target ({t}T)",
        )
        ax.plot(
            ms,
            [res[t]["q4_verif_ratios"][str(m)] for m in ms],
            "s-",
            linewidth=2.0,
            label=f"4-bit Target Cold-DRAM ({t}T)",
        )
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Verification Sequence Length M = K + 1 (Batch Size = 1)")
    ax.set_ylabel("Verification Cost Ratio  T_T(M) / T_T(1)")
    ax.set_title("(B) Target Verification Overhead: FP32 vs. Cold-DRAM 4-Bit")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, ncol=2)

    # (C) FP32 Target End-to-End Speedup vs K across 1, 2, 4 threads
    ax = axes[1, 0]
    for t in threads:
        ks = [r["K"] for r in res[t]["k_sweep"]]
        sps = [r["speedup_fp32_target"] for r in res[t]["k_sweep"]]
        opt = res[t]["optimal_fp32"]
        ax.plot(ks, sps, "o-", linewidth=2.2, label=f"{t}T (best K*={opt['K']}: {opt['speedup_fp32_target']:.2f}x)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Draft Length K")
    ax.set_ylabel("End-to-End Speedup (x)")
    ax.set_title(f"(C) FP32 Target + 2b/4b LUT Draft (B=1, alpha={alpha:.2f})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (D) Quantized 4-bit Target End-to-End Speedup vs K across 1, 2, 4 threads
    ax = axes[1, 1]
    for t in threads:
        ks = [r["K"] for r in res[t]["k_sweep"]]
        sps = [r["speedup_4bit_target"] for r in res[t]["k_sweep"]]
        opt = res[t]["optimal_4bit"]
        ax.plot(ks, sps, "s-", linewidth=2.2, label=f"{t}T (best K*={opt['K']}: {opt['speedup_4bit_target']:.2f}x)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Draft Length K")
    ax.set_ylabel("End-to-End Speedup (x)")
    ax.set_title(f"(D) Quantized 4-Bit Target (Cold DRAM) + 2b/4b LUT Draft (alpha={alpha:.2f})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        f"CPU Speculative Decoding by Compute Tier (1/2/4 Threads | {isa} | B=1 | alpha={alpha:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / "cpu_threads_and_targets.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Thesis-aligned CPU 1/2/4-thread evaluation.")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--flush-mb", type=int, default=64)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    run_thread_sweep(
        threads_list=args.threads,
        alpha=args.alpha,
        group_size=args.group_size,
        flush_mb=args.flush_mb,
        iters=args.iters,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
