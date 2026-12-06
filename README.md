# sub4bit-eagle-kernels

Fused **2-bit (`W2A16`) & Ternary (`{-1, 0, +1}`)** inference kernels built specifically for **EAGLE-3 speculative draft layers**, spanning both:

- **GPU Track (OpenAI Triton):** Coalesced 2-bit bit-packing (`4 × uint2` per `uint8`), unified affine register dequantization (`w = q * scale + zero`), autotuned fused Tensor Core GEMM (`M > 16`), and a **Split-K GEMV / small-M GEMM** path (`M ∈ {1, 2, 4, 8, 16}`) that keeps GPU SMs saturated during autoregressive draft decode and tree verification.
- **CPU Track (C++17 + AVX2 / ARM NEON):** Minimal single-file (~350 LOC) **T-MAC-style `g = 4` bit-serial LUT micro-kernel** using `_mm256_shuffle_epi8` (`VPSHUFB` on x86) and `vqtbl1q_s8` (`TBL` on ARM64) with zero floating-point multiplies in the inner loop—plus Python `ctypes` bindings and a standalone C++ CLI benchmark.

---

## Architecture Overview

```text
                Unified Packed Representation (w = q * scale + zero, q in {0,1,2,3})
                   ├── Asymmetric 2-bit (W2A16):  q in {0,1,2,3}, scale=(max-min)/3, zero=min
                   └── Symmetric Ternary (b1.58): q in {0,1,2},   scale=alpha,       zero=-alpha
                                                │
                   ┌────────────────────────────┴────────────────────────────┐
                   ▼                                                         ▼
    GPU Track: kernels/triton_w2a16.py                      CPU Track: kernels/cpu_lut_2bit.cpp
    • qweight: [K/4, N] uint8 (N-coalesced)                 • T-MAC g=4 bit-serial nibbles (N_TILE=32)
    • M=1: Split-K GEMV (1 byte/4 w, hoisted scale/zero)    • Precompute 16-entry int8 activation LUT
    • M=2..16: Split-K Fused GEMM (saturates all SMs)       • 128 1-bit MACs per AVX2 VPSHUFB / NEON TBL
    • M>16: Autotuned L2-swizzled Fused Tensor Core GEMM    • int16 group accumulation -> 1 FMA per group
```

---

## Repository Structure

```text
sub4bit-eagle-kernels/
├── packing/
│   └── pack_2bit.py                # W2A16 & ternary bit-packer, ref dequantizer, CPU bit-serial repacker
├── kernels/
│   ├── triton_w2a16.py             # Fused Triton GEMM + Split-K GEMV (M=1..64) + W2A16Linear nn.Module
│   ├── cpu_lut_2bit.cpp            # C++17 AVX2/NEON bit-serial LUT micro-kernel + naive unpack & FP32 baselines
│   └── cpu_lut.py                  # Auto-compiler & zero-dependency Python ctypes wrapper
├── models/
│   └── eagle3_draft_bench.py       # 1-layer EAGLE-3 draft block (fc + GQA + SwiGLU) end-to-end benchmark
├── benchmarks/
│   ├── roofline_bench.py           # GPU Roofline / HBM BW % peak + CPU LUT latency & speedup plots
│   └── cpu_spec_decode_sim.py      # CPU thesis bridge: 1-4 bit scaling, M=1..16 verif, lm_head, ideal vs real speedup
├── tests/
│   └── test_correctness.py         # Bit-packing, odd shapes, uint2/ternary, CPU AVX2 LUT, & GPU Triton tests
├── notebooks/
│   └── colab_gpu_cpu_benchmark.ipynb  # Turnkey Colab notebook for T4/L4/A100 GPU + Colab x86 CPU benchmarks
└── results/                        # Generated benchmark plots & JSON reports
```

---

## Verified Local CPU Results (x86_64 AVX2, `G=64`, `uint2`)

Measured with `g++ -O3 -std=c++17 -march=native -fopenmp` on canonical **Qwen3-1.7B** & **Llama-3.2-1B** EAGLE-3 draft shapes (`M = 1`):

| EAGLE-3 Layer Shape `(N × K)` | C++ AVX2 LUT (ms) | Eff. BW (GB/s) | Naive 2-Bit Unpack (ms) | PyTorch FP32 (ms) | Speedup vs. PyTorch FP32 | Speedup vs. Naive Unpack | Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3 fc (2048 × 4096)` | **0.197** | 16.0 | 1.505 | 1.057 | **5.36×** | **7.64×** | `0.99983` |
| `Qwen3 qkv (4096 × 2048)` | **0.157** | 20.0 | 1.496 | 1.234 | **7.84×** | **9.50×** | `0.99983` |
| `Qwen3 gate/up (6144 × 2048)` | **0.184** | 25.7 | 2.221 | 2.291 | **12.46×** | **12.08×** | `0.99972` |
| `Qwen3 down (2048 × 6144)` | **0.259** | 18.2 | 2.173 | 1.991 | **7.68×** | **8.39×** | `0.99983` |
| `Llama-1B gate/up (8192 × 2048)` | **0.219** | 28.7 | 2.856 | 3.280 | **14.94×** | **13.01×** | `0.99981` |

**Standalone C++ CLI (`6144 × 2048`, `M = 1`):** `0.134 ms` (**35.16 GB/s**, **16.99×** vs. C++ FP32, **10.50×** vs. naive 2-bit unpack, `cosine_sim = 0.999893`).

**End-to-End 1-Layer Qwen3-1.7B EAGLE-3 Draft Block (CPU, `past_kv = 256`):**
- Weight footprint: `234.88 MB` (FP32) → **`18.35 MB`** (`12.80×` smaller; `6.4×` smaller vs. FP16)
- `M = 1` draft step: `13.25 ms` (PyTorch FP32) / `270.90 ms` (unfused unpack) → **`3.48 ms`** (**`3.81×` vs. FP32**, `cos = 0.999883`)
- `M = 4` draft tree step: `19.95 ms` (PyTorch FP32) / `279.29 ms` (unfused unpack) → **`8.23 ms`** (**`2.42×` vs. FP32**, `cos = 0.999864`)

![CPU Bit-Serial AVX2 LUT Benchmark](results/cpu_lut_benchmark.png)

### CPU-First Speculative Decoding Analysis (Ideal Bandwidth Formula vs. Real Silicon)

Run `python -m benchmarks.cpu_spec_decode_sim --group-size 64 --out-dir results` to measure:
1. **Multi-bit scaling (`1/2/3/4-bit` AVX2 LUT vs. FP32):** Tracks bit-width down to `2-bit` (`~12.5×` vs. PyTorch FP32) before FP32 group-metadata + fixed OpenMP overhead flatten `1-bit`.
2. **Non-free CPU verification (`M = 1..16`, weight-stationary batched LUT GEMM):** Weight reuse amortizes DRAM bandwidth at `M = 2..3`, then crosses the CPU compute ceiling (`T(4) ≈ 1.7× T(1)`, `T(8) ≈ 2.4× T(1)`, `T(16) ≈ 5× T(1)`).
3. **Complete EAGLE-3 draft step (`body + lm_head`):** Shows why EAGLE-3’s reduced `32k` vocabulary + mixed-precision `4-bit` `lm_head` is essential (`94.8 ms` FP32 `152k` → `3.8 ms` mixed `2-bit` body + `4-bit` `32k` head).
4. **Ideal bandwidth model vs. real CPU speculative speedup:** Because CPU target verification $T_T(K+1)$ is compute-bound for $K \ge 3$, real CPU speedup peaks at small draft lengths (`K = 2`, ~`1.9×`) rather than rising monotonically to `K = 8` (`~3.2×`) as a bandwidth-only formula predicts.

![CPU Thesis Analysis](results/cpu_thesis_analysis.png)

---

## Quick Start

### 1. Google Colab (GPU Triton + CPU AVX2 — Recommended)
Open **[notebooks/colab_gpu_cpu_benchmark.ipynb](notebooks/colab_gpu_cpu_benchmark.ipynb)** on a Colab **T4 / L4 / A100** runtime to run:
1. Full `pytest` verification for both **Triton GPU (`GEMM` + `Split-K`)** and **C++ AVX2 LUT**.
2. GPU Latency, `% Peak HBM Bandwidth`, and **Hardware Roofline** plots (`results/gpu_latency_and_bandwidth.png`, `results/gpu_roofline.png`).
3. 1-layer EAGLE-3 draft latency comparison (`FP16` vs. `Unfused W2A16` vs. `Fused Triton GEMM` vs. `Fused Triton Split-K`) for both `uint2` and `ternary` modes.
4. Standalone C++17 AVX2 LUT benchmark on Colab's x86 CPU.

### 2. Local CLI Usage

```bash
# Run unit tests (auto-compiles C++17 AVX2/NEON library; runs Triton tests if CUDA+Triton exist)
pytest -v tests/test_correctness.py
# or without pytest:
python -m unittest -v tests/test_correctness.py

# Run GPU roofline + batch sweep (on CUDA + Triton)
python -m benchmarks.roofline_bench --track gpu --mode uint2 --group-size 64 --out-dir results

# Run CPU AVX2/NEON LUT benchmark + plots
python -m benchmarks.roofline_bench --track cpu --mode uint2 --group-size 64 --out-dir results

# Run 1-layer EAGLE-3 draft block end-to-end benchmark (auto picks cuda or cpu)
python -m models.eagle3_draft_bench --preset qwen3-1.7b --device auto --mode uint2 --group-size 64

# Compile & run standalone C++17 SIMD micro-benchmark (zero Python dependency)
g++ -O3 -std=c++17 -march=native -fopenmp -DBUILD_CLI kernels/cpu_lut_2bit.cpp -o cpu_lut_bench
./cpu_lut_bench 6144 2048 64 200
```
