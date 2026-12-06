"""CPU-First Sub-4-Bit Roofline & EAGLE-3 Speculative Decoding Speedup Analysis.

Directly tests the core assumptions of bandwidth-based speculative decoding models on real CPU silicon:
  1. Bit-Width Scaling (1-bit, 2-bit, 3-bit, 4-bit T-MAC AVX2/NEON LUT vs. FP32)
  2. Non-Free CPU Matrix Verification: measures T_target(M) / T_target(1) for M = 1..16
     using weight-stationary batched CPU LUT GEMM (DRAM-bound -> compute-bound transition)
  3. Complete EAGLE-3 Draft Step Breakdown: 1-layer body + mixed-precision lm_head
     (comparing 152k full vocab vs. EAGLE-3 32k reduced vocab at FP32 / 4-bit / 2-bit)
  4. Analytical Bandwidth Formula vs. Real Measured CPU Speculative Decoding Speedup
     across draft lengths K = 1..8 and token acceptance probabilities alpha.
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
    cpu_fp32_gemv,
    cpu_naive_unpack_gemv,
    get_cpu_lut_isa,
    prepare_naive_unpack_weights,
)
from packing.pack_2bit import quantize_and_pack_w2a16


def _cpu_time_ms(fn, warmup: int = 4, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples))


def expected_accepted_tokens(k: int, alpha: float) -> float:
    """Standard speculative decoding E[tau] for draft length K and acceptance probability alpha."""
    if abs(1.0 - alpha) < 1e-6:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def bench_bitwidth_scaling(
    n: int = 6144,
    k: int = 2048,
    group_size: int = 64,
    iters: int = 35,
) -> Dict:
    """Measure 1-bit, 2-bit, 3-bit, 4-bit LUT vs. Naive 2-bit Unpack vs. FP32."""
    torch.manual_seed(0)
    w = torch.randn((n, k), dtype=torch.float32) * 0.05
    x = torch.randn((1, k), dtype=torch.float32)
    x_np = x.numpy()
    w_np = w.numpy()

    ms_cpp_fp32 = _cpu_time_ms(lambda: cpu_fp32_gemv(x_np, w_np), warmup=3, iters=max(10, iters // 2))
    ms_torch_fp32 = _cpu_time_ms(lambda: F.linear(x, w), warmup=4, iters=iters)

    packed2 = quantize_and_pack_w2a16(w, group_size=group_size)
    q_nk, s_ng, z_ng, k_pad = prepare_naive_unpack_weights(packed2)
    ms_naive2 = _cpu_time_ms(
        lambda: cpu_naive_unpack_gemv(x_np, q_nk, s_ng, z_ng, k, k_pad, group_size),
        warmup=3,
        iters=max(10, iters // 2),
    )

    bits_rows = []
    for nbits in (1, 2, 3, 4):
        runner, w_deq = CPULutLinear.from_float(w, nbits=nbits, group_size=group_size)
        ref = (x @ w_deq.t()).numpy()
        out = runner.forward_numpy(x_np)
        cos = float(np.dot(out.ravel(), ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-12))
        ms = _cpu_time_ms(lambda: runner.forward_numpy(x_np), warmup=5, iters=iters)
        eff_bw = (runner.nbytes / 1e9) / (ms / 1e3)
        bits_rows.append(
            {
                "nbits": nbits,
                "effective_bpw": round(runner.effective_bpw, 3),
                "lut_ms": round(ms, 4),
                "eff_bw_gbps": round(eff_bw, 2),
                "speedup_vs_cpp_fp32": round(ms_cpp_fp32 / ms, 2),
                "speedup_vs_torch_fp32": round(ms_torch_fp32 / ms, 2),
                "cosine_sim": round(cos, 6),
            }
        )

    return {
        "shape": [n, k],
        "group_size": group_size,
        "cpp_fp32_ms": round(ms_cpp_fp32, 4),
        "torch_fp32_ms": round(ms_torch_fp32, 4),
        "naive_2bit_unpack_ms": round(ms_naive2, 4),
        "lut_by_bits": bits_rows,
    }


def bench_cpu_verification_scaling(
    batch_sizes: List[int] = (1, 2, 3, 4, 6, 8, 12, 16),
    group_size: int = 64,
    iters: int = 20,
) -> Dict:
    """Measure how 1 Qwen3-1.7B transformer layer scales with M=1..16 on CPU (4-bit target & 2-bit draft).

    Directly measures whether verifying M tokens is 'free' on CPU (T(M)/T(1) == 1) or
    compute-limited (T(M)/T(1) > 1).
    """
    torch.manual_seed(1)
    # Canonical Qwen3-1.7B transformer layer projections (excluding fc):
    # q(2048x2048), k(1024x2048), v(1024x2048), o(2048x2048), gate(6144x2048), up(6144x2048), down(2048x6144)
    layer_shapes = [
        ("qkv_fused", 4096, 2048),
        ("o_proj", 2048, 2048),
        ("gate_up_fused", 12288, 2048),
        ("down_proj", 2048, 6144),
    ]

    runners_4bit = []
    runners_2bit = []
    for _, n, k in layer_shapes:
        w = torch.randn((n, k), dtype=torch.float32) * 0.04
        r4, _ = CPULutLinear.from_float(w, nbits=4, group_size=group_size)
        r2, _ = CPULutLinear.from_float(w, nbits=2, group_size=group_size)
        runners_4bit.append((r4, k))
        runners_2bit.append((r2, k))

    rows = []
    t4_m1 = None
    t2_m1 = None

    for m in batch_sizes:
        xs = {k: np.random.randn(m, k).astype(np.float32) for k in (2048, 6144)}

        def run_4bit_layer():
            for r, k in runners_4bit:
                r.forward_numpy(xs[k])

        def run_2bit_layer():
            for r, k in runners_2bit:
                r.forward_numpy(xs[k])

        t4 = _cpu_time_ms(run_4bit_layer, warmup=3, iters=iters)
        t2 = _cpu_time_ms(run_2bit_layer, warmup=3, iters=iters)
        if t4_m1 is None:
            t4_m1 = t4
            t2_m1 = t2

        rows.append(
            {
                "M": m,
                "target_1layer_4bit_ms": round(t4, 4),
                "target_ratio_vs_m1": round(t4 / t4_m1, 3),
                "draft_1layer_2bit_ms": round(t2, 4),
                "draft_ratio_vs_m1": round(t2 / t2_m1, 3),
            }
        )

    return {
        "group_size": group_size,
        "layer_bytes_4bit_mb": round(sum(r.nbytes for r, _ in runners_4bit) / 1e6, 3),
        "layer_bytes_2bit_mb": round(sum(r.nbytes for r, _ in runners_2bit) / 1e6, 3),
        "sweep": rows,
    }


def bench_eagle3_draft_with_lm_head(
    group_size: int = 64,
    iters: int = 15,
) -> Dict:
    """Measure complete 1-layer EAGLE-3 draft step: body (fc + attn + MLP) + mixed-precision lm_head."""
    torch.manual_seed(2)
    h = 2048
    # EAGLE-3 draft body projections (Qwen3-1.7B)
    body_shapes = [
        (2048, 4096),   # fc (2H -> H)
        (4096, 2048),   # qkv
        (2048, 2048),   # o
        (12288, 2048),  # gate + up
        (2048, 6144),   # down
    ]

    xs = {
        2048: np.random.randn(1, 2048).astype(np.float32),
        4096: np.random.randn(1, 4096).astype(np.float32),
        6144: np.random.randn(1, 6144).astype(np.float32),
    }
    x_h_torch = torch.from_numpy(xs[2048])

    # 1. Measure body in 2-bit LUT, 4-bit LUT, Naive 2-bit unpack, and FP32 PyTorch
    body_2bit, body_4bit, body_fp32, body_naive = [], [], [], []
    for n, k in body_shapes:
        w = torch.randn((n, k), dtype=torch.float32) * 0.04
        r2, _ = CPULutLinear.from_float(w, nbits=2, group_size=group_size)
        r4, _ = CPULutLinear.from_float(w, nbits=4, group_size=group_size)
        p2 = quantize_and_pack_w2a16(w, group_size=group_size)
        body_2bit.append((r2, k))
        body_4bit.append((r4, k))
        body_fp32.append((w, k))
        body_naive.append((prepare_naive_unpack_weights(p2), k))

    ms_body_2bit = _cpu_time_ms(lambda: [r.forward_numpy(xs[k]) for r, k in body_2bit], warmup=3, iters=iters)
    ms_body_4bit = _cpu_time_ms(lambda: [r.forward_numpy(xs[k]) for r, k in body_4bit], warmup=3, iters=iters)
    ms_body_fp32 = _cpu_time_ms(
        lambda: [F.linear(torch.from_numpy(xs[k]), w) for w, k in body_fp32], warmup=3, iters=max(8, iters // 2)
    )
    ms_body_naive2 = _cpu_time_ms(
        lambda: [cpu_naive_unpack_gemv(xs[k], q, s, z, k, kp, group_size) for (q, s, z, kp), k in body_naive],
        warmup=2,
        iters=max(5, iters // 3),
    )

    # 2. Measure lm_head: EAGLE-3 reduced 32k vocab (actual) vs. Qwen3 full 152k vocab (extrapolated/measured)
    # Using 32,768 vocab directly on CPU; 151,936 scaled from 32,768 to avoid 1.2 GB RAM spike in Colab
    v_reduced = 32768
    v_full = 151936
    w_lm32 = torch.randn((v_reduced, h), dtype=torch.float32) * 0.02
    lm32_2bit, _ = CPULutLinear.from_float(w_lm32, nbits=2, group_size=group_size)
    lm32_4bit, _ = CPULutLinear.from_float(w_lm32, nbits=4, group_size=group_size)

    ms_lm32_fp32 = _cpu_time_ms(lambda: F.linear(x_h_torch, w_lm32), warmup=3, iters=max(8, iters // 2))
    ms_lm32_4bit = _cpu_time_ms(lambda: lm32_4bit.forward_numpy(xs[2048]), warmup=3, iters=iters)
    ms_lm32_2bit = _cpu_time_ms(lambda: lm32_2bit.forward_numpy(xs[2048]), warmup=3, iters=iters)
    ms_lm152_fp32_est = ms_lm32_fp32 * (v_full / v_reduced)

    configs = [
        {
            "label": "FP32 Body + FP32 152k Head",
            "body_ms": round(ms_body_fp32, 3),
            "lm_head_ms": round(ms_lm152_fp32_est, 3),
            "total_ms": round(ms_body_fp32 + ms_lm152_fp32_est, 3),
        },
        {
            "label": "Naive 2-bit Body + 4-bit 32k Head",
            "body_ms": round(ms_body_naive2, 3),
            "lm_head_ms": round(ms_lm32_4bit, 3),
            "total_ms": round(ms_body_naive2 + ms_lm32_4bit, 3),
        },
        {
            "label": "2-bit LUT Body + FP32 32k Head",
            "body_ms": round(ms_body_2bit, 3),
            "lm_head_ms": round(ms_lm32_fp32, 3),
            "total_ms": round(ms_body_2bit + ms_lm32_fp32, 3),
        },
        {
            "label": "4-bit LUT Body + 4-bit 32k Head",
            "body_ms": round(ms_body_4bit, 3),
            "lm_head_ms": round(ms_lm32_4bit, 3),
            "total_ms": round(ms_body_4bit + ms_lm32_4bit, 3),
        },
        {
            "label": "2-bit LUT Body + 4-bit 32k Head\n(Mixed-Prec EAGLE-3)",
            "body_ms": round(ms_body_2bit, 3),
            "lm_head_ms": round(ms_lm32_4bit, 3),
            "total_ms": round(ms_body_2bit + ms_lm32_4bit, 3),
        },
        {
            "label": "2-bit LUT Body + 2-bit 32k Head",
            "body_ms": round(ms_body_2bit, 3),
            "lm_head_ms": round(ms_lm32_2bit, 3),
            "total_ms": round(ms_body_2bit + ms_lm32_2bit, 3),
        },
    ]

    return {
        "vocab_reduced": v_reduced,
        "vocab_full": v_full,
        "body_2bit_ms": round(ms_body_2bit, 3),
        "body_4bit_ms": round(ms_body_4bit, 3),
        "body_naive2_ms": round(ms_body_naive2, 3),
        "body_fp32_ms": round(ms_body_fp32, 3),
        "lm32_2bit_ms": round(ms_lm32_2bit, 3),
        "lm32_4bit_ms": round(ms_lm32_4bit, 3),
        "lm32_fp32_ms": round(ms_lm32_fp32, 3),
        "configs": configs,
    }


def simulate_speculative_speedup(
    verif_data: Dict,
    draft_data: Dict,
    num_target_layers: int = 28,  # Qwen3-1.7B has 28 layers
    alphas: List[float] = (0.65, 0.75, 0.85),
    draft_lengths: List[int] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> Dict:
    """Compare Ideal Bandwidth Formula vs. Real Measured CPU Speculative Decoding Speedup."""
    # Map M -> measured 4-bit target 1-layer ms (interpolate smoothly if needed)
    m_pts = np.array([r["M"] for r in verif_data["sweep"]], dtype=np.float64)
    t4_pts = np.array([r["target_1layer_4bit_ms"] for r in verif_data["sweep"]], dtype=np.float64)

    def target_step_ms(m: int) -> float:
        layer_ms = float(np.interp(m, m_pts, t4_pts))
        # Full target = 28 layers (4-bit) + 152k 4-bit lm_head (scaled from 32k 4-bit)
        lm_target_ms = draft_data["lm32_4bit_ms"] * (draft_data["vocab_full"] / draft_data["vocab_reduced"])
        # Target lm_head also scales sub-linearly with M like a 4-bit layer
        ratio = layer_ms / float(t4_pts[0])
        return num_target_layers * layer_ms + lm_target_ms * ratio

    t_target_1 = target_step_ms(1)

    # Draft step times:
    # 1. Ideal bandwidth formula (ignoring lm_head & assuming verification T_T(K+1) == T_T(1) is free!)
    #    1 draft layer at 2.5 bpw vs 28 target layers at 4.5 bpw
    t_draft_ideal = (t_target_1 / num_target_layers) * (2.5 / 4.5)
    # 2. Real CPU mixed-precision EAGLE-3 (2-bit LUT body + 4-bit LUT 32k lm_head)
    t_draft_lut_mixed = draft_data["body_2bit_ms"] + draft_data["lm32_4bit_ms"]
    # 3. Real CPU naive 2-bit unpack wall (naive 2-bit body + 4-bit 32k lm_head)
    t_draft_naive = draft_data["body_naive2_ms"] + draft_data["lm32_4bit_ms"]
    # 4. Real CPU FP32 draft (FP32 body + FP32 32k lm_head)
    t_draft_fp32 = draft_data["body_fp32_ms"] + draft_data["lm32_fp32_ms"]

    curves = {}
    for alpha in alphas:
        rows = []
        for k in draft_lengths:
            e_tau = expected_accepted_tokens(k, alpha)
            t_verif_real = target_step_ms(k + 1)

            sp_ideal = (e_tau * t_target_1) / (k * t_draft_ideal + t_target_1)
            sp_lut_free_verif = (e_tau * t_target_1) / (k * t_draft_lut_mixed + t_target_1)
            sp_lut_real = (e_tau * t_target_1) / (k * t_draft_lut_mixed + t_verif_real)
            sp_naive_real = (e_tau * t_target_1) / (k * t_draft_naive + t_verif_real)
            sp_fp32_real = (e_tau * t_target_1) / (k * t_draft_fp32 + t_verif_real)

            rows.append(
                {
                    "K": k,
                    "E_tau": round(e_tau, 3),
                    "target_verify_ms": round(t_verif_real, 2),
                    "speedup_ideal_bw_formula": round(sp_ideal, 3),
                    "speedup_lut_if_verif_free": round(sp_lut_free_verif, 3),
                    "speedup_real_cpu_lut": round(sp_lut_real, 3),
                    "speedup_real_cpu_naive_unpack": round(sp_naive_real, 3),
                    "speedup_real_cpu_fp32_draft": round(sp_fp32_real, 3),
                }
            )
        curves[f"alpha={alpha:.2f}"] = rows

    return {
        "target_model": f"Qwen3-1.7B ({num_target_layers} layers, 4-bit LUT)",
        "target_decode_m1_ms": round(t_target_1, 2),
        "target_decode_tok_s": round(1000.0 / t_target_1, 2),
        "draft_ideal_bw_ms": round(t_draft_ideal, 3),
        "draft_lut_mixed_ms": round(t_draft_lut_mixed, 3),
        "draft_naive_unpack_ms": round(t_draft_naive, 3),
        "draft_fp32_ms": round(t_draft_fp32, 3),
        "curves": curves,
    }


def _plot_cpu_thesis_analysis(payload: Dict, out_dir: Path) -> None:
    isa = payload["isa"]
    bw_data = payload["bitwidth_scaling"]
    verif = payload["verification_scaling"]
    draft = payload["eagle3_draft_breakdown"]
    sim = payload["speculative_simulation"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    # Panel A: Bit-width scaling (1, 2, 3, 4-bit LUT vs FP32 & Ideal linear scaling)
    ax = axes[0, 0]
    rows = bw_data["lut_by_bits"]
    bits = [r["nbits"] for r in rows]
    sp_meas = [r["speedup_vs_cpp_fp32"] for r in rows]
    # Anchor ideal linear scaling to 4-bit measured speedup so slope is directly comparable
    sp_4bit = sp_meas[-1]
    sp_ideal_slope = [sp_4bit * (4.0 / b) for b in bits]
    ax.plot(bits, sp_meas, "o-", linewidth=2.4, markersize=8, label=f"Measured {isa} Bit-Serial LUT")
    ax.plot(bits, sp_ideal_slope, "--", linewidth=1.8, color="gray", label="Ideal 1/b Linear Scaling (anchored at 4-bit)")
    ax.axhline(bw_data["cpp_fp32_ms"] / bw_data["naive_2bit_unpack_ms"], color="tab:red", linestyle=":", linewidth=2,
               label="Naive 2-Bit Unpack-FMA (Unpacking Wall)")
    ax.set_xticks(bits, [f"{b}-bit\n({r['lut_ms']:.2f} ms)" for b, r in zip(bits, rows)])
    ax.set_ylabel("Speedup vs. C++ FP32 GEMV (x)")
    ax.set_title(f"(A) Bit-Width Scaling on CPU ({isa})\nN={bw_data['shape'][0]}, K={bw_data['shape'][1]}, G={bw_data['group_size']}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel B: Non-free CPU target verification T(M) / T(1)
    ax = axes[0, 1]
    sw = verif["sweep"]
    ms = [r["M"] for r in sw]
    ax.plot(ms, [r["target_ratio_vs_m1"] for r in sw], "D-", linewidth=2.2, label="Target Layer (4-bit LUT, Weight-Stationary)")
    ax.plot(ms, [r["draft_ratio_vs_m1"] for r in sw], "s-", linewidth=2.2, label="Draft Layer (2-bit LUT, Weight-Stationary)")
    ax.axhline(1.0, color="green", linestyle="--", linewidth=1.6, label="Ideal Bandwidth-Only Assumption (Verification Free)")
    ax.plot(ms, ms, ":", color="gray", linewidth=1.4, label="Pure Compute-Bound Limit (Linear O(M))")
    ax.set_ylim(0.5, max(max(r["target_ratio_vs_m1"] for r in sw) * 1.25, 4.0))
    ax.set_xlabel("Verification Batch Size M (Draft Tree / K+1 Tokens)")
    ax.set_ylabel("Latency Ratio  T(M) / T(1)")
    ax.set_title("(B) CPU Matrix Ops Are NOT Free: Memory -> Compute Crossover")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel C: Complete EAGLE-3 Draft Step Breakdown (Body vs lm_head)
    ax = axes[1, 0]
    cfgs = draft["configs"]
    labels = [c["label"] for c in cfgs]
    y_pos = np.arange(len(cfgs))
    body_vals = [c["body_ms"] for c in cfgs]
    head_vals = [c["lm_head_ms"] for c in cfgs]
    ax.barh(y_pos, body_vals, label="1-Layer EAGLE-3 Body (fc + GQA + SwiGLU)")
    ax.barh(y_pos, head_vals, left=body_vals, label="Draft lm_head (Vocab Projection)")
    ax.set_yticks(y_pos, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Draft Step Latency (ms) — lower is better")
    ax.set_title("(C) Full EAGLE-3 Draft Step: Why Mixed-Precision & 32k Vocab Matter")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel D: Ideal Bandwidth Formula vs Real Measured CPU Speculative Speedup (alpha = 0.75)
    ax = axes[1, 1]
    curve = sim["curves"]["alpha=0.75"]
    ks = [r["K"] for r in curve]
    ax.plot(ks, [r["speedup_ideal_bw_formula"] for r in curve], "--", linewidth=2, color="gray",
            label="Thesis Ideal BW Formula (Free Verif, No lm_head)")
    ax.plot(ks, [r["speedup_lut_if_verif_free"] for r in curve], "^--", linewidth=1.8,
            label="Measured LUT Draft (If Target Verif Were Free)")
    ax.plot(ks, [r["speedup_real_cpu_lut"] for r in curve], "o-", linewidth=2.5,
            label="Real Measured CPU (2-bit/4-bit LUT + Real T_T(K+1))")
    ax.plot(ks, [r["speedup_real_cpu_fp32_draft"] for r in curve], "s-", linewidth=1.8,
            label="Real CPU w/ FP32 Draft (32k Head)")
    ax.plot(ks, [r["speedup_real_cpu_naive_unpack"] for r in curve], "x:", linewidth=2, color="tab:red",
            label="Real CPU w/ Naive 2-Bit Unpack (Unpacking Wall)")
    ax.axhline(1.0, color="black", linestyle="-", linewidth=1, alpha=0.6)
    ax.set_xticks(ks)
    ax.set_xlabel("Draft Length K (Verifying M = K + 1 Tokens)")
    ax.set_ylabel("End-to-End Token Speedup (x)")
    ax.set_title("(D) Ideal BW Model vs. Real Measured CPU Speedup (alpha = 0.75)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"CPU-First Sub-4-Bit EAGLE-3 Systems Analysis ({isa} | Qwen3-1.7B Target @ 4-bit LUT)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / "cpu_thesis_analysis.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run CPU-first sub-4-bit & EAGLE-3 speedup analysis.")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()

    build_cpu_lut_lib()
    isa = get_cpu_lut_isa()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [1/4] Bit-Width Scaling on CPU ({isa}, G={args.group_size}) ===")
    bw_data = bench_bitwidth_scaling(group_size=args.group_size, iters=args.iters)
    print(f"  C++ FP32: {bw_data['cpp_fp32_ms']:.3f} ms | PyTorch FP32: {bw_data['torch_fp32_ms']:.3f} ms | Naive 2-bit Unpack: {bw_data['naive_2bit_unpack_ms']:.3f} ms")
    for r in bw_data["lut_by_bits"]:
        print(
            f"  {r['nbits']}-bit LUT ({r['effective_bpw']:.2f} bpw): {r['lut_ms']:.3f} ms | "
            f"{r['eff_bw_gbps']:5.1f} GB/s | {r['speedup_vs_cpp_fp32']:5.2f}x vs C++ FP32 | "
            f"{r['speedup_vs_torch_fp32']:5.2f}x vs PyTorch | cos={r['cosine_sim']:.5f}"
        )

    print(f"\n=== [2/4] CPU Verification Batch Scaling (Weight-Stationary M=1..16) ===")
    verif_data = bench_cpu_verification_scaling(group_size=args.group_size, iters=max(10, args.iters // 2))
    for r in verif_data["sweep"]:
        print(
            f"  M={r['M']:2d} | Target 1-Layer (4-bit): {r['target_1layer_4bit_ms']:6.3f} ms "
            f"(T(M)/T(1) = {r['target_ratio_vs_m1']:.2f}x) | "
            f"Draft 1-Layer (2-bit): {r['draft_1layer_2bit_ms']:6.3f} ms ({r['draft_ratio_vs_m1']:.2f}x)"
        )

    print(f"\n=== [3/4] Complete EAGLE-3 Draft Step Breakdown (Body + Mixed-Precision lm_head) ===")
    draft_data = bench_eagle3_draft_with_lm_head(group_size=args.group_size, iters=max(8, args.iters // 2))
    for c in draft_data["configs"]:
        lbl = c["label"].replace("\n", " ")
        print(f"  {lbl:50s}: body={c['body_ms']:6.2f} ms + head={c['lm_head_ms']:6.2f} ms = {c['total_ms']:6.2f} ms")

    print(f"\n=== [4/4] Thesis Bandwidth Formula vs. Real Measured CPU Speedup (alpha=0.75) ===")
    sim_data = simulate_speculative_speedup(verif_data, draft_data)
    print(
        f"  Target decode (M=1): {sim_data['target_decode_m1_ms']:.1f} ms ({sim_data['target_decode_tok_s']:.1f} tok/s) | "
        f"Draft (Ideal BW): {sim_data['draft_ideal_bw_ms']:.2f} ms | "
        f"Draft (Real 2b+4b LUT): {sim_data['draft_lut_mixed_ms']:.2f} ms | "
        f"Draft (Naive Unpack): {sim_data['draft_naive_unpack_ms']:.2f} ms"
    )
    for r in sim_data["curves"]["alpha=0.75"]:
        print(
            f"  K={r['K']} (E[tau]={r['E_tau']:.2f}, T_verif={r['target_verify_ms']:5.1f} ms) | "
            f"Ideal BW: {r['speedup_ideal_bw_formula']:.2f}x | "
            f"Real CPU LUT: {r['speedup_real_cpu_lut']:.2f}x | "
            f"FP32 Draft: {r['speedup_real_cpu_fp32_draft']:.2f}x | "
            f"Naive Unpack: {r['speedup_real_cpu_naive_unpack']:.2f}x"
        )

    payload = {
        "isa": isa,
        "bitwidth_scaling": bw_data,
        "verification_scaling": verif_data,
        "eagle3_draft_breakdown": draft_data,
        "speculative_simulation": sim_data,
    }
    (out_dir / "cpu_thesis_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_cpu_thesis_analysis(payload, out_dir)
    print(f"\nSaved plot to {out_dir / 'cpu_thesis_analysis.png'}")


if __name__ == "__main__":
    main()
