"""Fused W2A16 (2-bit & Ternary) Triton GPU Kernels: Autotuned GEMM + Split-K GEMV.

Key Design Choices:
1. Unified Affine Dequantization in Registers:
       w = q * scale + zero,  q in {0, 1, 2, 3}
   Supports both asymmetric 2-bit W2A16 and symmetric BitNet-style ternary {-1, 0, +1}
   using a single FMA per weight with zero extra branches.

2. Two Specialized Execution Paths:
   - Small-M Decode / Speculative Verification (M == 1 -> Split-K GEMV, 1 < M <= 16 -> Split-K GEMM):
     Splits the reduction dimension K across multiple thread blocks (SPLIT_K = 4..8) so that
     small batch sizes (like EAGLE-3 draft decode M=1 or tree verification M=4..8) still saturate
     all GPU SMs and HBM bandwidth. For M == 1, avoids wasted 16x Tensor Core M-padding by
     reading 1 packed uint8 per 4 weights directly and hoisting group scale/zero multiplies out
     of the inner 4-weight unpack loop.
   - Medium/Large-M Prefill / Batched Verification (M > 16 -> Autotuned Fused GEMM):
     Uses L2-cache-friendly 2D PID swizzling (GROUP_SIZE_M) and in-register unpack directly
     into FP16 Tensor Core `tl.dot` with FP32 accumulation.

3. Portable W2A16Linear nn.Module:
   Dispatches to Triton on CUDA (when Triton is installed), optional C++ AVX2/NEON LUT on CPU,
   or exact reference dequantization fallback so models and unit tests run anywhere.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn

from packing.pack_2bit import (
    PackedW2Tensor,
    QuantMode,
    quantize_and_pack_ternary,
    quantize_and_pack_w2a16,
    unfused_w2a16_linear,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    def _get_gemm_autotune_configs():
        return [
            triton.Config(
                {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
        ]

    @triton.autotune(
        configs=_get_gemm_autotune_configs(),
        key=["M", "N", "K", "GROUP_SIZE"],
    )
    @triton.jit
    def _w2a16_fused_gemm_kernel(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        out_ptr,
        M,
        N,
        K,
        K_packed,
        stride_xm,
        stride_xk,
        stride_qk,
        stride_qn,
        stride_sg,
        stride_sn,
        stride_zg,
        stride_zn,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Fused in-register 2-bit unpack + FP16 Tensor Core GEMM (Y = X @ W_deq^T)."""
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k_base = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        num_k_tiles = tl.cdiv(K, BLOCK_K)

        for tile_idx in range(0, num_k_tiles):
            k_start = tile_idx * BLOCK_K
            offs_k = k_start + offs_k_base
            mask_k = offs_k < K

            # 1. Load activation tile A: [BLOCK_M, BLOCK_K] FP16
            x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float16)

            # 2. Load packed 2-bit weights (4 weights per uint8 along K) and unpack in registers
            k_byte = offs_k >> 2
            k_shift = (offs_k & 3) * 2
            q_ptrs = qweight_ptr + k_byte[:, None] * stride_qk + offs_n[None, :] * stride_qn
            packed = tl.load(
                q_ptrs,
                mask=(k_byte[:, None] < K_packed) & mask_n[None, :],
                other=0,
            ).to(tl.int32)
            w_q = ((packed >> k_shift[:, None]) & 0x3).to(tl.float16)

            # 3. Load group scales & zeros and fuse dequantization into registers
            if GROUP_SIZE >= BLOCK_K and (GROUP_SIZE % BLOCK_K == 0):
                g_idx = k_start // GROUP_SIZE
                scale = tl.load(
                    scales_ptr + g_idx * stride_sg + offs_n * stride_sn,
                    mask=mask_n,
                    other=0.0,
                ).to(tl.float16)
                zero = tl.load(
                    zeros_ptr + g_idx * stride_zg + offs_n * stride_zn,
                    mask=mask_n,
                    other=0.0,
                ).to(tl.float16)
                w = w_q * scale[None, :] + zero[None, :]
            else:
                g_ids = offs_k // GROUP_SIZE
                scale = tl.load(
                    scales_ptr + g_ids[:, None] * stride_sg + offs_n[None, :] * stride_sn,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float16)
                zero = tl.load(
                    zeros_ptr + g_ids[:, None] * stride_zg + offs_n[None, :] * stride_zn,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float16)
                w = w_q * scale + zero

            # 4. Tensor Core MMA with FP32 accumulation
            acc = tl.dot(a, w, acc=acc)

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _w2a16_splitk_gemv_m1_kernel(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        partials_ptr,
        N,
        K,
        K_packed,
        stride_xk,
        stride_qk,
        stride_qn,
        stride_sg,
        stride_sn,
        stride_zg,
        stride_zn,
        stride_pk,
        stride_pn,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Dedicated M=1 Split-K GEMV kernel: 1 byte load per 4 weights + hoisted scale/zero.

        Grid: (cdiv(N, BLOCK_N), SPLIT_K)
        Requires GROUP_SIZE % BLOCK_K == 0 and BLOCK_K % 4 == 0.
        """
        pid_n = tl.program_id(axis=0)
        pid_k = tl.program_id(axis=1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        offs_kp_base = tl.arange(0, BLOCK_K // 4)

        num_k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
        tile_start = pid_k * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, num_k_tiles)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for tile_idx in range(tile_start, tile_end):
            k_start = tile_idx * BLOCK_K
            offs_kp = (k_start >> 2) + offs_kp_base

            # Load 4 consecutive activation elements per packed byte (masked to 0 past K)
            k0 = offs_kp * 4
            k1 = k0 + 1
            k2 = k0 + 2
            k3 = k0 + 3
            a0 = tl.load(x_ptr + k0 * stride_xk, mask=k0 < K, other=0.0).to(tl.float32)
            a1 = tl.load(x_ptr + k1 * stride_xk, mask=k1 < K, other=0.0).to(tl.float32)
            a2 = tl.load(x_ptr + k2 * stride_xk, mask=k2 < K, other=0.0).to(tl.float32)
            a3 = tl.load(x_ptr + k3 * stride_xk, mask=k3 < K, other=0.0).to(tl.float32)
            sum_a = tl.sum(a0 + a1 + a2 + a3, axis=0)

            # Single coalesced uint8 load: [BLOCK_K // 4, BLOCK_N] -> 1 byte per 4 weights
            q_ptrs = qweight_ptr + offs_kp[:, None] * stride_qk + offs_n[None, :] * stride_qn
            packed = tl.load(
                q_ptrs,
                mask=(offs_kp[:, None] < K_packed) & mask_n[None, :],
                other=0,
            ).to(tl.int32)

            # Register unpack & integer-weight dot product before scale/zero hoisting
            q0 = (packed & 0x3).to(tl.float32)
            q1 = ((packed >> 2) & 0x3).to(tl.float32)
            q2 = ((packed >> 4) & 0x3).to(tl.float32)
            q3 = ((packed >> 6) & 0x3).to(tl.float32)

            dot_q = tl.sum(
                a0[:, None] * q0 + a1[:, None] * q1 + a2[:, None] * q2 + a3[:, None] * q3,
                axis=0,
            )

            # Hoisted affine dequantization: 1 scale multiply + 1 zero FMA per BLOCK_K weights
            g_idx = k_start // GROUP_SIZE
            scale = tl.load(
                scales_ptr + g_idx * stride_sg + offs_n * stride_sn,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            zero = tl.load(
                zeros_ptr + g_idx * stride_zg + offs_n * stride_zn,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)

            acc += dot_q * scale + sum_a * zero

        p_ptrs = partials_ptr + pid_k * stride_pk + offs_n * stride_pn
        tl.store(p_ptrs, acc, mask=mask_n)

    @triton.jit
    def _w2a16_splitk_gemm_kernel(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        partials_ptr,
        M,
        N,
        K,
        K_packed,
        stride_xm,
        stride_xk,
        stride_qk,
        stride_qn,
        stride_sg,
        stride_sn,
        stride_zg,
        stride_zn,
        stride_pk,
        stride_pm,
        stride_pn,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Split-K fused W2A16 GEMM for small speculative-verification batch sizes (M=2..16).

        Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K)
        """
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        pid_k = tl.program_id(axis=2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k_base = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        num_k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
        tile_start = pid_k * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, num_k_tiles)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for tile_idx in range(tile_start, tile_end):
            k_start = tile_idx * BLOCK_K
            offs_k = k_start + offs_k_base
            mask_k = offs_k < K

            x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float16)

            k_byte = offs_k >> 2
            k_shift = (offs_k & 3) * 2
            q_ptrs = qweight_ptr + k_byte[:, None] * stride_qk + offs_n[None, :] * stride_qn
            packed = tl.load(
                q_ptrs,
                mask=(k_byte[:, None] < K_packed) & mask_n[None, :],
                other=0,
            ).to(tl.int32)
            w_q = ((packed >> k_shift[:, None]) & 0x3).to(tl.float16)

            if GROUP_SIZE >= BLOCK_K and (GROUP_SIZE % BLOCK_K == 0):
                g_idx = k_start // GROUP_SIZE
                scale = tl.load(
                    scales_ptr + g_idx * stride_sg + offs_n * stride_sn,
                    mask=mask_n,
                    other=0.0,
                ).to(tl.float16)
                zero = tl.load(
                    zeros_ptr + g_idx * stride_zg + offs_n * stride_zn,
                    mask=mask_n,
                    other=0.0,
                ).to(tl.float16)
                w = w_q * scale[None, :] + zero[None, :]
            else:
                g_ids = offs_k // GROUP_SIZE
                scale = tl.load(
                    scales_ptr + g_ids[:, None] * stride_sg + offs_n[None, :] * stride_sn,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float16)
                zero = tl.load(
                    zeros_ptr + g_ids[:, None] * stride_zg + offs_n[None, :] * stride_zn,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float16)
                w = w_q * scale + zero

            acc = tl.dot(a, w, acc=acc)

        p_ptrs = (
            partials_ptr
            + pid_k * stride_pk
            + offs_m[:, None] * stride_pm
            + offs_n[None, :] * stride_pn
        )
        tl.store(p_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _choose_splitk_block_k(group_size: int) -> int:
    for bk in (64, 32, 16):
        if group_size >= bk and group_size % bk == 0:
            return bk
    return 64


def _choose_split_k(n: int, k: int, block_n: int, block_k: int) -> int:
    """Pick Split-K factor to keep GPU SMs saturated without over-splitting tiny K."""
    num_k_tiles = math.ceil(k / block_k)
    num_n_blocks = math.ceil(n / block_n)
    # Target at least ~256 total thread blocks to saturate T4 (40 SMs) / L4 (58 SMs) / A100 (108 SMs)
    if num_k_tiles <= 2:
        return 1
    if num_n_blocks >= 192:
        desired = 4
    elif num_n_blocks >= 64:
        desired = 8
    else:
        desired = 16
    return max(1, min(desired, num_k_tiles))


def triton_w2a16_gemm(
    x: torch.Tensor,
    packed: PackedW2Tensor,
) -> torch.Tensor:
    """Run autotuned fused Triton W2A16 GEMM (no Split-K)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed. Run on a Linux/Colab CUDA GPU with triton>=2.2.")
    if not x.is_cuda:
        raise ValueError("triton_w2a16_gemm requires CUDA tensors.")

    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, packed.in_features).to(torch.float16).contiguous()
    M, K = x_2d.shape
    N = packed.out_features
    K_packed = packed.qweight.shape[0]

    out = torch.empty((M, N), device=x.device, dtype=torch.float16)

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

    _w2a16_fused_gemm_kernel[grid](
        x_2d,
        packed.qweight,
        packed.scales,
        packed.zeros,
        out,
        M,
        N,
        K,
        K_packed,
        x_2d.stride(0),
        x_2d.stride(1),
        packed.qweight.stride(0),
        packed.qweight.stride(1),
        packed.scales.stride(0),
        packed.scales.stride(1),
        packed.zeros.stride(0),
        packed.zeros.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=packed.group_size,
    )

    if packed.bias is not None:
        out = out + packed.bias.to(out.dtype)
    return out.reshape(*orig_shape, N)


def triton_w2a16_splitk_gemv(
    x: torch.Tensor,
    packed: PackedW2Tensor,
    split_k: Optional[int] = None,
    block_n: int = 64,
) -> torch.Tensor:
    """Run Split-K fused Triton W2A16 kernel optimized for small M (decode & EAGLE-3 verification).

    - When M == 1 and group_size is divisible by 16/32/64: uses the dedicated register-hoisted
      M=1 GEMV kernel (1 byte load per 4 weights, zero Tensor Core padding).
    - Otherwise (M > 1 or non-standard group_size): uses the Split-K Tensor Core GEMM kernel.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed. Run on a Linux/Colab CUDA GPU with triton>=2.2.")
    if not x.is_cuda:
        raise ValueError("triton_w2a16_splitk_gemv requires CUDA tensors.")

    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, packed.in_features).to(torch.float16).contiguous()
    M, K = x_2d.shape
    N = packed.out_features
    K_packed = packed.qweight.shape[0]
    g = packed.group_size

    can_use_m1_fast = M == 1 and any(g >= bk and g % bk == 0 for bk in (64, 32, 16))

    if can_use_m1_fast:
        block_k = _choose_splitk_block_k(g)
        sk = split_k if split_k is not None else _choose_split_k(N, K, block_n, block_k)
        partials = torch.empty((sk, N), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(N, block_n), sk)
        _w2a16_splitk_gemv_m1_kernel[grid](
            x_2d,
            packed.qweight,
            packed.scales,
            packed.zeros,
            partials,
            N,
            K,
            K_packed,
            x_2d.stride(1),
            packed.qweight.stride(0),
            packed.qweight.stride(1),
            packed.scales.stride(0),
            packed.scales.stride(1),
            packed.zeros.stride(0),
            packed.zeros.stride(1),
            partials.stride(0),
            partials.stride(1),
            GROUP_SIZE=g,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=sk,
            num_warps=4,
            num_stages=2,
        )
        out = partials.sum(dim=0, keepdim=True).to(torch.float16)
    else:
        block_m = 16
        block_k = 64 if g >= 64 else 32
        sk = split_k if split_k is not None else _choose_split_k(N, K, block_n, block_k)
        partials = torch.empty((sk, M, N), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), sk)
        _w2a16_splitk_gemm_kernel[grid](
            x_2d,
            packed.qweight,
            packed.scales,
            packed.zeros,
            partials,
            M,
            N,
            K,
            K_packed,
            x_2d.stride(0),
            x_2d.stride(1),
            packed.qweight.stride(0),
            packed.qweight.stride(1),
            packed.scales.stride(0),
            packed.scales.stride(1),
            packed.zeros.stride(0),
            packed.zeros.stride(1),
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            GROUP_SIZE=g,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=sk,
            num_warps=4,
            num_stages=3,
        )
        out = partials.sum(dim=0).to(torch.float16)

    if packed.bias is not None:
        out = out + packed.bias.to(out.dtype)
    return out.reshape(*orig_shape, N)


def triton_w2a16_linear(
    x: torch.Tensor,
    packed: PackedW2Tensor,
    split_k_threshold: int = 16,
    force_mode: Optional[Literal["auto", "gemm", "splitk"]] = "auto",
) -> torch.Tensor:
    """Unified Triton W2A16 linear entrypoint dispatching between Split-K and GEMM."""
    m = x.numel() // packed.in_features
    if force_mode == "splitk" or (force_mode == "auto" and m <= split_k_threshold):
        return triton_w2a16_splitk_gemv(x, packed)
    return triton_w2a16_gemm(x, packed)


class W2A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear using packed 2-bit / ternary weights.

    Backends:
        - "auto": Triton on CUDA (if available), else C++ AVX2/NEON LUT on CPU (if compiled),
                  else unfused reference fallback.
        - "triton": Fused Triton GPU kernel (Split-K for small M, GEMM for larger M).
        - "triton_gemm": Force non-Split-K Triton GEMM.
        - "triton_splitk": Force Split-K Triton kernel.
        - "cpu_lut": C++17 AVX2/NEON bit-serial LUT micro-kernel.
        - "unfused": Unfused unpack-then-F.linear baseline.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 64,
        mode: QuantMode = "uint2",
        bias: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.mode: QuantMode = mode
        self.backend = backend

        # Initialize buffers with empty packed layout (populated via from_float / pack_weight)
        k_pad = ((in_features + group_size - 1) // group_size) * group_size
        num_groups = k_pad // group_size
        self.register_buffer("qweight", torch.zeros((k_pad // 4, out_features), dtype=torch.uint8))
        self.register_buffer("scales", torch.ones((num_groups, out_features), dtype=torch.float16))
        self.register_buffer("zeros", torch.zeros((num_groups, out_features), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.float16))
        else:
            self.register_buffer("bias", None)

        self._cpu_lut_cache = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 64,
        mode: QuantMode = "uint2",
        backend: str = "auto",
    ) -> "W2A16Linear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            group_size=group_size,
            mode=mode,
            bias=linear.bias is not None,
            backend=backend,
        )
        layer.pack_weight(linear.weight.data, linear.bias.data if linear.bias is not None else None)
        return layer.to(linear.weight.device)

    def pack_weight(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        if self.mode == "ternary":
            packed = quantize_and_pack_ternary(weight, group_size=self.group_size, bias=bias)
        else:
            packed = quantize_and_pack_w2a16(weight, group_size=self.group_size, bias=bias)

        self.qweight = packed.qweight
        self.scales = packed.scales
        self.zeros = packed.zeros
        self.bias = packed.bias
        self._cpu_lut_cache = None

    def as_packed(self) -> PackedW2Tensor:
        return PackedW2Tensor(
            qweight=self.qweight,
            scales=self.scales,
            zeros=self.zeros,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.group_size,
            mode=self.mode,
            bias=self.bias,
        )

    def _get_cpu_lut_runner(self):
        if self._cpu_lut_cache is None:
            from kernels.cpu_lut import CPULutLinear

            self._cpu_lut_cache = CPULutLinear.from_packed(self.as_packed())
        return self._cpu_lut_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed = self.as_packed()
        backend = self.backend

        if backend == "auto":
            if x.is_cuda and HAS_TRITON:
                backend = "triton"
            elif not x.is_cuda:
                from kernels.cpu_lut import is_cpu_lut_available

                backend = "cpu_lut" if is_cpu_lut_available() else "unfused"
            else:
                backend = "unfused"

        if backend == "triton":
            return triton_w2a16_linear(x, packed, force_mode="auto")
        if backend == "triton_gemm":
            return triton_w2a16_gemm(x, packed)
        if backend == "triton_splitk":
            return triton_w2a16_splitk_gemv(x, packed)
        if backend == "cpu_lut":
            runner = self._get_cpu_lut_runner()
            return runner(x)
        if backend == "unfused":
            return unfused_w2a16_linear(x, packed)
        raise ValueError(f"Unknown backend: {backend}")
