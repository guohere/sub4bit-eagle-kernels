"""Roofline, Effective Bandwidth, and Latency Benchmarks for Sub-4-Bit GPU & CPU Kernels.

Measures real EAGLE-3 draft layer shapes (Qwen3-1.7B & Llama-3.2-1B):
  - GPU Track (Colab T4 / L4 / A100):
      PyTorch FP16 vs. Unfused W2A16 vs. Fused Triton GEMM vs. Fused Triton Split-K
      across M in {1, 2, 4, 8, 16, 32, 64}.
      Generates:
        1) Latency & Effective HBM Bandwidth (% Peak) vs. Batch Size M
        2) Log-Log Hardware Roofline Plot (Achieved GFLOP/s vs. Arithmetic Intensity)
  - CPU Track (x86 AVX2 / ARM NEON):
      C++17 Bit-Serial g=4 LUT (PSHUFB/TBL) vs. Naive C++ 2-bit Unpack-FMA vs. C++ FP32 GEMV
      across EAGLE-3 layer shapes (M=1 decode & M=4 draft step).
      Generates:
        1) CPU Latency, Effective Bandwidth, and Speedup Chart across EAGLE-3 layers
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from kernels.triton_w2a16 import (
    HAS_TRITON,
    triton_w2a16_gemm,
    triton_w2a16_linear,
    triton_w2a16_splitk_gemv,
)
from packing.pack_2bit import (
    QuantMode,
    dequantize_w2a16,
    quantize_and_pack_ternary,
    quantize_and_pack_w2a16,
    unfused_w2a16_linear,
)

# Canonical EAGLE-3 draft layer linear shapes (name, N=out_features, K=in_features)
EAGLE3_SHAPES: List[Tuple[str, int, int]] = [
    ("Qwen3 fc (2H->H)", 2048, 4096),
    ("Qwen3 qkv (H->2H)", 4096, 2048),
    ("Qwen3 gate/up (H->3H)", 6144, 2048),
    ("Qwen3 down (3H->H)", 2048, 6144),
    ("Llama1B gate/up (H->4H)", 8192, 2048),
]

# Known peak specs: (peak_hbm_gbps, peak_fp16_tflops)
GPU_SPECS: Dict[str, Tuple[float, float]] = {
    "T4": (320.0, 65.0),
    "L4": (300.0, 121.0),
    "A100": (1555.0, 312.0),
    "A100-SXM4-80GB": (2039.0, 312.0),
    "H100": (3350.0, 989.0),
    "V100": (900.0, 125.0),
    "RTX 3090": (936.0, 142.0),
    "RTX 4090": (1008.0, 330.0),
}


def detect_gpu_specs() -> Tuple[str, float, float]:
    name = torch.cuda.get_device_name(0)
    for key, (bw, tflops) in GPU_SPECS.items():
        if key.lower() in name.lower():
            return name, bw, tflops
    return name, 300.0, 100.0


def _cuda_time_ms(fn, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _cpu_time_ms(fn, warmup: int = 5, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


def run_gpu_benchmark(
    out_dir: Path,
    group_size: int = 64,
    mode: QuantMode = "uint2",
    batch_sizes: List[int] = (1, 2, 4, 8, 16, 32, 64),
    sweep_shape: Tuple[int, int] = (6144, 2048),
) -> Dict:
    if not torch.cuda.is_available() or not HAS_TRITON:
        raise RuntimeError("GPU benchmark requires CUDA and Triton installed.")

    gpu_name, peak_bw_gbps, peak_fp16_tflops = detect_gpu_specs()
    N, K = sweep_shape
    torch.manual_seed(42)

    w_fp16 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.05
    packed = (
        quantize_and_pack_ternary(w_fp16, group_size=group_size)
        if mode == "ternary"
        else quantize_and_pack_w2a16(w_fp16, group_size=group_size)
    ).to("cuda")

    w_fp16_bytes = N * K * 2
    w_w2_bytes = packed.nbytes

    print(f"\n=== GPU Roofline & Batch Sweep ({gpu_name}, Peak HBM ~{peak_bw_gbps:.0f} GB/s) ===")
    print(f"Shape: N={N}, K={K}, mode={mode}, G={group_size}, eff_bpw={packed.effective_bpw:.2f}")

    sweep_records = []
    for M in batch_sizes:
        x = torch.randn((M, K), device="cuda", dtype=torch.float16)
        flops = 2.0 * M * N * K
        act_bytes = (M * K + M * N) * 2

        ms_fp16 = _cuda_time_ms(lambda: F.linear(x, w_fp16))
        ms_unfused = _cuda_time_ms(lambda: unfused_w2a16_linear(x, packed))
        ms_gemm = _cuda_time_ms(lambda: triton_w2a16_gemm(x, packed))
        ms_splitk = _cuda_time_ms(lambda: triton_w2a16_splitk_gemv(x, packed))
        ms_auto = _cuda_time_ms(lambda: triton_w2a16_linear(x, packed))

        # Effective HBM traffic (minimum theoretical bytes moved from HBM)
        bytes_fp16 = w_fp16_bytes + act_bytes
        bytes_w2 = w_w2_bytes + act_bytes
        # Unfused writes full FP16 W to HBM then reads it back
        bytes_unfused_actual = w_w2_bytes + 2 * w_fp16_bytes + act_bytes

        rec = {
            "M": M,
            "flops": flops,
            "fp16": {
                "ms": ms_fp16,
                "bw_gbps": (bytes_fp16 / 1e9) / (ms_fp16 / 1e3),
                "tflops": (flops / 1e12) / (ms_fp16 / 1e3),
                "ai": flops / bytes_fp16,
            },
            "unfused_w2": {
                "ms": ms_unfused,
                "bw_gbps": (bytes_w2 / 1e9) / (ms_unfused / 1e3),
                "actual_traffic_gbps": (bytes_unfused_actual / 1e9) / (ms_unfused / 1e3),
                "tflops": (flops / 1e12) / (ms_unfused / 1e3),
                "ai": flops / bytes_unfused_actual,
            },
            "triton_gemm": {
                "ms": ms_gemm,
                "bw_gbps": (bytes_w2 / 1e9) / (ms_gemm / 1e3),
                "tflops": (flops / 1e12) / (ms_gemm / 1e3),
                "ai": flops / bytes_w2,
            },
            "triton_splitk": {
                "ms": ms_splitk,
                "bw_gbps": (bytes_w2 / 1e9) / (ms_splitk / 1e3),
                "tflops": (flops / 1e12) / (ms_splitk / 1e3),
                "ai": flops / bytes_w2,
            },
            "triton_auto": {
                "ms": ms_auto,
                "bw_gbps": (bytes_w2 / 1e9) / (ms_auto / 1e3),
                "pct_peak_bw": 100.0 * ((bytes_w2 / 1e9) / (ms_auto / 1e3)) / peak_bw_gbps,
                "tflops": (flops / 1e12) / (ms_auto / 1e3),
                "ai": flops / bytes_w2,
            },
        }
        sweep_records.append(rec)

        print(
            f"  M={M:2d} | FP16: {ms_fp16:6.3f} ms | Unfused: {ms_unfused:6.3f} ms | "
            f"Triton GEMM: {ms_gemm:6.3f} ms | Split-K: {ms_splitk:6.3f} ms | "
            f"Auto: {ms_auto:6.3f} ms ({ms_fp16/ms_auto:.2f}x vs FP16, {ms_unfused/ms_auto:.2f}x vs Unfused, "
            f"{rec['triton_auto']['bw_gbps']:.1f} GB/s = {rec['triton_auto']['pct_peak_bw']:.1f}% peak)"
        )

    # Also benchmark all canonical EAGLE-3 shapes at M=1 and M=4
    shape_records = []
    print("\n=== Canonical EAGLE-3 Shapes (GPU M=1 & M=4) ===")
    for sname, sn, sk in EAGLE3_SHAPES:
        w = torch.randn((sn, sk), device="cuda", dtype=torch.float16) * 0.05
        p = (
            quantize_and_pack_ternary(w, group_size=group_size)
            if mode == "ternary"
            else quantize_and_pack_w2a16(w, group_size=group_size)
        ).to("cuda")
        for m_val in (1, 4):
            xm = torch.randn((m_val, sk), device="cuda", dtype=torch.float16)
            t_fp16 = _cuda_time_ms(lambda: F.linear(xm, w))
            t_unf = _cuda_time_ms(lambda: unfused_w2a16_linear(xm, p))
            t_tri = _cuda_time_ms(lambda: triton_w2a16_linear(xm, p))
            bw_tri = ((p.nbytes + (m_val * sk + m_val * sn) * 2) / 1e9) / (t_tri / 1e3)
            shape_records.append(
                {
                    "shape": sname,
                    "N": sn,
                    "K": sk,
                    "M": m_val,
                    "fp16_ms": t_fp16,
                    "unfused_ms": t_unf,
                    "triton_ms": t_tri,
                    "speedup_vs_fp16": t_fp16 / t_tri,
                    "speedup_vs_unfused": t_unf / t_tri,
                    "triton_bw_gbps": bw_tri,
                }
            )
            print(
                f"  {sname:24s} M={m_val} | FP16 {t_fp16:6.3f} ms | Unfused {t_unf:6.3f} ms | "
                f"Triton {t_tri:6.3f} ms ({t_fp16/t_tri:.2f}x FP16, {t_unf/t_tri:.2f}x Unfused, {bw_tri:.1f} GB/s)"
            )

    payload = {
        "hardware": gpu_name,
        "peak_hbm_gbps": peak_bw_gbps,
        "peak_fp16_tflops": peak_fp16_tflops,
        "mode": mode,
        "group_size": group_size,
        "effective_bpw": packed.effective_bpw,
        "sweep_shape": {"N": N, "K": K},
        "batch_sweep": sweep_records,
        "eagle3_shapes": shape_records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gpu_roofline_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_gpu_results(payload, out_dir)
    return payload


def _plot_gpu_results(data: Dict, out_dir: Path) -> None:
    sweep = data["batch_sweep"]
    ms = [r["M"] for r in sweep]
    x_pos = np.arange(len(ms))

    # Plot 1: Latency & Bandwidth Utilization vs Batch Size M
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(x_pos, [r["fp16"]["ms"] for r in sweep], "o-", label="PyTorch FP16 (cuBLAS)", linewidth=2)
    ax1.plot(x_pos, [r["unfused_w2"]["ms"] for r in sweep], "s--", label="Unfused W2A16 (Unpack Wall)", linewidth=2)
    ax1.plot(x_pos, [r["triton_gemm"]["ms"] for r in sweep], "^-", label="Fused Triton W2A16 (GEMM)", linewidth=2)
    ax1.plot(x_pos, [r["triton_splitk"]["ms"] for r in sweep], "D-", label="Fused Triton W2A16 (Split-K)", linewidth=2.2)
    ax1.set_xticks(x_pos, [str(m) for m in ms])
    ax1.set_xlabel("Batch Size M (Decode / Speculative Verification Tokens)")
    ax1.set_ylabel("Latency (ms) — lower is better")
    ax1.set_title(f"Latency vs. Batch Size M\n{data['hardware']} | N={data['sweep_shape']['N']}, K={data['sweep_shape']['K']}")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    peak_bw = data["peak_hbm_gbps"]
    ax2.plot(x_pos, [r["fp16"]["bw_gbps"] for r in sweep], "o-", label="PyTorch FP16 HBM BW", linewidth=2)
    ax2.plot(x_pos, [r["triton_gemm"]["bw_gbps"] for r in sweep], "^-", label="Triton W2A16 GEMM (Eff. W2 BW)", linewidth=2)
    ax2.plot(x_pos, [r["triton_splitk"]["bw_gbps"] for r in sweep], "D-", label="Triton W2A16 Split-K (Eff. W2 BW)", linewidth=2.2)
    ax2.axhline(peak_bw, color="red", linestyle=":", linewidth=1.8, label=f"Peak HBM ({peak_bw:.0f} GB/s)")
    ax2.set_xticks(x_pos, [str(m) for m in ms])
    ax2.set_xlabel("Batch Size M")
    ax2.set_ylabel("Effective HBM Bandwidth (GB/s)")
    ax2.set_title("HBM Bandwidth Utilization vs. Batch Size M")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "gpu_latency_and_bandwidth.png", dpi=160)
    plt.close(fig)

    # Plot 2: Hardware Roofline
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    peak_tflops = data["peak_fp16_tflops"]
    ai_grid = np.logspace(-1, 3.2, 300)
    roof = np.minimum(peak_tflops, (ai_grid * peak_bw) / 1e3)  # TFLOP/s
    ax.loglog(ai_grid, roof, "k-", linewidth=2.2, label=f"{data['hardware']} Roofline ({peak_bw:.0f} GB/s, {peak_tflops:.0f} TFLOPS)")

    ax.scatter(
        [r["fp16"]["ai"] for r in sweep],
        [r["fp16"]["tflops"] for r in sweep],
        s=65,
        marker="o",
        label="PyTorch FP16 (M=1..64)",
    )
    ax.scatter(
        [r["unfused_w2"]["ai"] for r in sweep],
        [r["unfused_w2"]["tflops"] for r in sweep],
        s=65,
        marker="s",
        label="Unfused W2A16 (M=1..64)",
    )
    ax.scatter(
        [r["triton_auto"]["ai"] for r in sweep],
        [r["triton_auto"]["tflops"] for r in sweep],
        s=85,
        marker="D",
        label="Fused Triton W2A16 Auto/Split-K (M=1..64)",
    )

    for r in sweep:
        if r["M"] in (1, 4, 16, 64):
            ax.annotate(
                f"M={r['M']}",
                (r["triton_auto"]["ai"], r["triton_auto"]["tflops"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8.5,
            )

    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Achieved Throughput (TFLOP/s)")
    ax.set_title(f"Sub-4-Bit Roofline Analysis on {data['hardware']} (W2A16 vs. FP16)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "gpu_roofline.png", dpi=160)
    plt.close(fig)


def run_cpu_benchmark(
    out_dir: Path,
    group_size: int = 64,
    mode: QuantMode = "uint2",
    iters: int = 40,
) -> Dict:
    from kernels.cpu_lut import (
        CPULutLinear,
        build_cpu_lut_lib,
        cpu_fp32_gemv,
        cpu_naive_unpack_gemv,
        get_cpu_lut_isa,
        prepare_naive_unpack_weights,
    )

    build_cpu_lut_lib()
    isa = get_cpu_lut_isa()
    torch.manual_seed(42)

    print(f"\n=== CPU Bit-Serial LUT Micro-Kernel Benchmark (ISA: {isa}, mode={mode}, G={group_size}) ===")
    records = []

    for sname, N, K in EAGLE3_SHAPES:
        w = torch.randn((N, K), dtype=torch.float32) * 0.05
        packed = (
            quantize_and_pack_ternary(w, group_size=group_size)
            if mode == "ternary"
            else quantize_and_pack_w2a16(w, group_size=group_size)
        )
        w_deq = dequantize_w2a16(packed, dtype=torch.float32)
        w_np = w_deq.numpy()

        lut_runner = CPULutLinear.from_packed(packed)
        q_nk, s_ng, z_ng, k_pad = prepare_naive_unpack_weights(packed)

        x = torch.randn((1, K), dtype=torch.float32)
        x_np = x.numpy()

        out_ref = (x @ w_deq.t()).numpy()
        out_lut = lut_runner.forward_numpy(x_np)
        cos_sim = float(
            np.dot(out_lut.ravel(), out_ref.ravel())
            / (np.linalg.norm(out_lut) * np.linalg.norm(out_ref) + 1e-12)
        )
        max_err = float(np.max(np.abs(out_lut - out_ref)))

        ms_lut = _cpu_time_ms(lambda: lut_runner.forward_numpy(x_np), warmup=5, iters=iters)
        ms_naive = _cpu_time_ms(
            lambda: cpu_naive_unpack_gemv(x_np, q_nk, s_ng, z_ng, K, k_pad, group_size),
            warmup=3,
            iters=max(10, iters // 2),
        )
        ms_cpp_fp32 = _cpu_time_ms(
            lambda: cpu_fp32_gemv(x_np, w_np),
            warmup=3,
            iters=max(10, iters // 2),
        )
        ms_torch_fp32 = _cpu_time_ms(lambda: F.linear(x, w_deq), warmup=5, iters=iters)

        w2_bytes = lut_runner.nbytes
        fp32_bytes = N * K * 4
        rec = {
            "shape": sname,
            "N": N,
            "K": K,
            "lut_ms": ms_lut,
            "naive_unpack_ms": ms_naive,
            "cpp_fp32_ms": ms_cpp_fp32,
            "torch_fp32_ms": ms_torch_fp32,
            "lut_eff_bw_gbps": (w2_bytes / 1e9) / (ms_lut / 1e3),
            "fp32_eff_bw_gbps": (fp32_bytes / 1e9) / (ms_cpp_fp32 / 1e3),
            "speedup_vs_cpp_fp32": ms_cpp_fp32 / ms_lut,
            "speedup_vs_naive_unpack": ms_naive / ms_lut,
            "speedup_vs_torch_fp32": ms_torch_fp32 / ms_lut,
            "cosine_sim": cos_sim,
            "max_abs_err": max_err,
        }
        records.append(rec)
        print(
            f"  {sname:24s} | LUT({isa}): {ms_lut:6.3f} ms ({rec['lut_eff_bw_gbps']:5.1f} GB/s) | "
            f"NaiveUnpack: {ms_naive:6.3f} ms ({rec['speedup_vs_naive_unpack']:.2f}x) | "
            f"C++FP32: {ms_cpp_fp32:6.3f} ms ({rec['speedup_vs_cpp_fp32']:.2f}x) | "
            f"PyTorch: {ms_torch_fp32:6.3f} ms ({rec['speedup_vs_torch_fp32']:.2f}x) | cos={cos_sim:.5f}"
        )

    payload = {
        "isa": isa,
        "mode": mode,
        "group_size": group_size,
        "shapes": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_lut_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_cpu_results(payload, out_dir)
    return payload


def _plot_cpu_results(data: Dict, out_dir: Path) -> None:
    recs = data["shapes"]
    labels = [r["shape"].replace(" (", "\n(") for r in recs]
    x = np.arange(len(recs))
    w = 0.2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))

    ax1.bar(x - 1.5 * w, [r["cpp_fp32_ms"] for r in recs], width=w, label="C++ FP32 GEMV")
    ax1.bar(x - 0.5 * w, [r["naive_unpack_ms"] for r in recs], width=w, label="Naive C++ 2-Bit Unpack-FMA")
    ax1.bar(x + 0.5 * w, [r["torch_fp32_ms"] for r in recs], width=w, label="PyTorch FP32 F.linear")
    ax1.bar(x + 1.5 * w, [r["lut_ms"] for r in recs], width=w, label=f"C++ Bit-Serial LUT ({data['isa']})")
    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylabel("Latency (ms) — lower is better")
    ax1.set_title(f"CPU M=1 GEMV Latency on EAGLE-3 Draft Shapes ({data['isa']})")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    w2 = 0.28
    ax2.bar(x - w2, [r["speedup_vs_cpp_fp32"] for r in recs], width=w2, label="vs. C++ FP32 GEMV")
    ax2.bar(x, [r["speedup_vs_naive_unpack"] for r in recs], width=w2, label="vs. Naive 2-Bit Unpack")
    ax2.bar(x + w2, [r["speedup_vs_torch_fp32"] for r in recs], width=w2, label="vs. PyTorch FP32")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax2.set_xticks(x, labels, fontsize=8.5)
    ax2.set_ylabel("Speedup (x) — higher is better")
    ax2.set_title(f"Bit-Serial {data['isa']} LUT Speedup (2-Bit vs. Baselines)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "cpu_lut_benchmark.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run GPU roofline and/or CPU LUT benchmarks.")
    parser.add_argument("--track", choices=["auto", "gpu", "cpu", "both"], default="auto")
    parser.add_argument("--mode", choices=["uint2", "ternary"], default="uint2")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    track = args.track
    if track == "auto":
        track = "both" if (torch.cuda.is_available() and HAS_TRITON) else "cpu"

    if track in ("gpu", "both"):
        run_gpu_benchmark(out_dir=out_dir, group_size=args.group_size, mode=args.mode)
    if track in ("cpu", "both"):
        run_cpu_benchmark(out_dir=out_dir, group_size=args.group_size, mode=args.mode)


if __name__ == "__main__":
    main()
