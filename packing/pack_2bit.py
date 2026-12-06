"""Sub-4-bit (W2A16 & Ternary) bit-packing, reference dequantization, and CPU LUT repacking.

Weight Representation (Unified Affine Form):
    w_dequant = scale * q + zero,   q in {0, 1, 2, 3}

    - Asymmetric 2-bit (W2A16):
        q in {0, 1, 2, 3}, scale = (w_max - w_min) / 3, zero = w_min
    - Symmetric Ternary (BitNet b1.58 / QAT {-1, 0, +1}):
        q in {0, 1, 2} representing {-1, 0, +1}, scale = alpha, zero = -alpha
        => scale * q + zero = alpha * (q - 1) in {-alpha, 0, +alpha}

GPU Packed Layout (Coalesced along N for Triton GEMM / Split-K):
    qweight: uint8 tensor of shape [K_padded // 4, N]
        Byte at (k_byte, n) stores 4 consecutive K-elements:
        q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)
    scales:  float16 tensor of shape [num_groups, N]
    zeros:   float16 tensor of shape [num_groups, N]

CPU Bit-Serial LUT Layout (T-MAC g=4 style for AVX2 PSHUFB / ARM NEON TBL):
    For each output tile of 32 rows (N_TILE = 32), each K-group, and each 4-element
    K-subblock (g = 4), we pack bit-plane 0 and bit-plane 1 separately:
        - Each 4-bit nibble stores the 4 bits for (k, k+1, k+2, k+3) of one output row.
        - Two output rows (row r and row r + 16) are packed into 1 byte:
          byte[r] = nibble(row r) | (nibble(row r + 16) << 4)  for r in 0..15.
        - Layout shape: [num_n_tiles, num_k_groups, group_size // 4, 2, 16] (uint8)
          where axis 3 is bit-plane (0 = LSB, 1 = MSB) and axis 4 is 16 bytes for 32 rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import torch


QuantMode = Literal["uint2", "ternary"]


@dataclass
class PackedW2Tensor:
    """Container for packed 2-bit / ternary linear layer weights.

    Stores weights for Y = X @ W^T where X is [M, K] and W is [N, K].
    """

    qweight: torch.Tensor  # [K_padded // 4, N], uint8
    scales: torch.Tensor  # [num_groups, N], float16
    zeros: torch.Tensor  # [num_groups, N], float16
    in_features: int  # Original K
    out_features: int  # N
    group_size: int
    mode: QuantMode = "uint2"
    bias: Optional[torch.Tensor] = None  # [N], float16 or None

    @property
    def k_padded(self) -> int:
        return int(self.qweight.shape[0]) * 4

    @property
    def num_groups(self) -> int:
        return int(self.scales.shape[0])

    @property
    def effective_bpw(self) -> float:
        """Effective bits per weight including FP16 scales & zeros metadata."""
        weight_bits = self.qweight.numel() * 8
        meta_bits = (self.scales.numel() + self.zeros.numel()) * 16
        return (weight_bits + meta_bits) / (self.in_features * self.out_features)

    @property
    def nbytes(self) -> int:
        total = (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.zeros.numel() * self.zeros.element_size()
        )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def to(self, device: torch.device | str) -> "PackedW2Tensor":
        return PackedW2Tensor(
            qweight=self.qweight.to(device),
            scales=self.scales.to(device),
            zeros=self.zeros.to(device),
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.group_size,
            mode=self.mode,
            bias=self.bias.to(device) if self.bias is not None else None,
        )


def _pad_k_multiple(k: int, multiple: int) -> int:
    return ((k + multiple - 1) // multiple) * multiple


def pack_uint2_weights(q_kn: torch.Tensor) -> torch.Tensor:
    """Pack integer weights in {0, 1, 2, 3} of shape [K, N] into [K_pad // 4, N] uint8.

    Four consecutive K-values are packed LSB-first into each byte:
        packed[kb, n] = q[4*kb, n] | (q[4*kb+1, n] << 2) | (q[4*kb+2, n] << 4) | (q[4*kb+3, n] << 6)
    """
    if q_kn.ndim != 2:
        raise ValueError(f"Expected 2D tensor [K, N], got shape {tuple(q_kn.shape)}")
    k, n = q_kn.shape
    q_u8 = q_kn.to(torch.uint8)
    if torch.any(q_u8 > 3):
        raise ValueError("Quantized values must be in {0, 1, 2, 3}.")

    k_pad = _pad_k_multiple(k, 4)
    if k_pad != k:
        pad = torch.zeros((k_pad - k, n), dtype=torch.uint8, device=q_u8.device)
        q_u8 = torch.cat([q_u8, pad], dim=0)

    q_4 = q_u8.view(k_pad // 4, 4, n)
    packed = (
        (q_4[:, 0, :] & 0x3)
        | ((q_4[:, 1, :] & 0x3) << 2)
        | ((q_4[:, 2, :] & 0x3) << 4)
        | ((q_4[:, 3, :] & 0x3) << 6)
    )
    return packed.contiguous()


def unpack_uint2_weights(packed: torch.Tensor, in_features: Optional[int] = None) -> torch.Tensor:
    """Unpack [K_pad // 4, N] uint8 packed tensor back to [K, N] uint8 in {0, 1, 2, 3}."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError(f"Expected 2D uint8 tensor, got {packed.dtype} {tuple(packed.shape)}")
    k_packed, n = packed.shape
    q0 = packed & 0x3
    q1 = (packed >> 2) & 0x3
    q2 = (packed >> 4) & 0x3
    q3 = (packed >> 6) & 0x3
    q = torch.stack([q0, q1, q2, q3], dim=1).reshape(k_packed * 4, n)
    if in_features is not None:
        q = q[:in_features, :]
    return q.contiguous()


def quantize_and_pack_w2a16(
    weight: torch.Tensor,
    group_size: int = 64,
    bias: Optional[torch.Tensor] = None,
) -> PackedW2Tensor:
    """Quantize FP32/FP16 weight [N, K] into asymmetric 2-bit W2A16 packed format.

    Args:
        weight: Float tensor of shape [out_features (N), in_features (K)].
        group_size: Number of consecutive input channels sharing one (scale, zero).
                    Must be a positive multiple of 4 (typically 64 or 128).
        bias: Optional bias vector [N].
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size <= 0 or group_size % 4 != 0:
        raise ValueError(f"group_size must be a positive multiple of 4, got {group_size}")

    n, k = weight.shape
    w_kn = weight.detach().to(torch.float32).t().contiguous()  # [K, N]
    k_pad = _pad_k_multiple(k, group_size)
    if k_pad != k:
        pad = torch.zeros((k_pad - k, n), dtype=torch.float32, device=w_kn.device)
        w_kn_pad = torch.cat([w_kn, pad], dim=0)
    else:
        w_kn_pad = w_kn

    num_groups = k_pad // group_size
    w_grouped = w_kn_pad.view(num_groups, group_size, n)

    w_min = w_grouped.amin(dim=1)  # [num_groups, N]
    w_max = w_grouped.amax(dim=1)  # [num_groups, N]
    scale = (w_max - w_min) / 3.0
    # Avoid division by zero for constant groups
    safe_scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))

    q_grouped = torch.round((w_grouped - w_min[:, None, :]) / safe_scale[:, None, :]).clamp(0, 3)
    q_grouped = torch.where(scale[:, None, :] > 1e-8, q_grouped, torch.zeros_like(q_grouped))
    q_kn = q_grouped.view(k_pad, n).to(torch.uint8)

    # Zero out padded tail rows if K was padded
    if k_pad != k:
        q_kn[k:, :] = 0

    qweight = pack_uint2_weights(q_kn)
    scales_fp16 = scale.to(torch.float16).contiguous()
    zeros_fp16 = w_min.to(torch.float16).contiguous()
    bias_fp16 = bias.detach().to(torch.float16).contiguous() if bias is not None else None

    return PackedW2Tensor(
        qweight=qweight,
        scales=scales_fp16,
        zeros=zeros_fp16,
        in_features=k,
        out_features=n,
        group_size=group_size,
        mode="uint2",
        bias=bias_fp16,
    )


def quantize_and_pack_ternary(
    weight: torch.Tensor,
    group_size: int = 64,
    bias: Optional[torch.Tensor] = None,
) -> PackedW2Tensor:
    """Quantize FP32/FP16 weight [N, K] into BitNet b1.58-style ternary {-1, 0, +1}.

    Uses absmean scaling per group (Ma et al., 2024):
        alpha_g = mean(|W_g|)
        t = clip(round(W_g / alpha_g), -1, +1)  in {-1, 0, +1}
        q = t + 1                               in {0, 1, 2}
    Stored using the exact same affine representation:
        scale = alpha_g,  zero = -alpha_g
        => scale * q + zero = alpha_g * (q - 1) = alpha_g * t
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size <= 0 or group_size % 4 != 0:
        raise ValueError(f"group_size must be a positive multiple of 4, got {group_size}")

    n, k = weight.shape
    w_kn = weight.detach().to(torch.float32).t().contiguous()  # [K, N]
    k_pad = _pad_k_multiple(k, group_size)
    if k_pad != k:
        pad = torch.zeros((k_pad - k, n), dtype=torch.float32, device=w_kn.device)
        w_kn_pad = torch.cat([w_kn, pad], dim=0)
    else:
        w_kn_pad = w_kn

    num_groups = k_pad // group_size
    w_grouped = w_kn_pad.view(num_groups, group_size, n)

    # Absmean scale per group (ignoring padded zeros in the last group if K is unaligned)
    if k_pad != k:
        mask = torch.zeros((k_pad, 1), dtype=torch.float32, device=w_kn.device)
        mask[:k, :] = 1.0
        mask_g = mask.view(num_groups, group_size, 1)
        counts = mask_g.sum(dim=1).clamp(min=1.0)
        alpha = (w_grouped.abs() * mask_g).sum(dim=1) / counts
    else:
        alpha = w_grouped.abs().mean(dim=1)  # [num_groups, N]

    safe_alpha = torch.where(alpha > 1e-8, alpha, torch.ones_like(alpha))
    t_grouped = torch.round(w_grouped / safe_alpha[:, None, :]).clamp(-1, 1)
    t_grouped = torch.where(alpha[:, None, :] > 1e-8, t_grouped, torch.zeros_like(t_grouped))

    # Map {-1, 0, +1} -> {0, 1, 2}
    q_kn = (t_grouped + 1).view(k_pad, n).to(torch.uint8)
    if k_pad != k:
        # Map padded rows to q=1 (which dequantizes to 0.0)
        q_kn[k:, :] = 1

    qweight = pack_uint2_weights(q_kn)
    scales_fp16 = alpha.to(torch.float16).contiguous()
    zeros_fp16 = (-alpha).to(torch.float16).contiguous()
    bias_fp16 = bias.detach().to(torch.float16).contiguous() if bias is not None else None

    return PackedW2Tensor(
        qweight=qweight,
        scales=scales_fp16,
        zeros=zeros_fp16,
        in_features=k,
        out_features=n,
        group_size=group_size,
        mode="ternary",
        bias=bias_fp16,
    )


def dequantize_w2a16(
    packed: PackedW2Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reference dequantization returning W_dequant of shape [N, K] (standard nn.Linear shape)."""
    q_kn = unpack_uint2_weights(packed.qweight).to(dtype)  # [K_pad, N]
    k_pad, n = q_kn.shape
    g = packed.group_size
    num_groups = k_pad // g

    scales = packed.scales.to(dtype)  # [num_groups, N]
    zeros = packed.zeros.to(dtype)  # [num_groups, N]

    w_kn = (q_kn.view(num_groups, g, n) * scales[:, None, :] + zeros[:, None, :]).view(k_pad, n)
    w_nk = w_kn[: packed.in_features, :].t().contiguous()  # [N, K]
    return w_nk


def unfused_w2a16_linear(
    x: torch.Tensor,
    packed: PackedW2Tensor,
) -> torch.Tensor:
    """Baseline unfused W2A16 linear: materializes full FP16 W in memory, then calls F.linear.

    This is the exact 'unpacking wall' baseline we beat with fused Triton / CPU LUT kernels.
    """
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, packed.in_features)
    w_dequant = dequantize_w2a16(packed, dtype=x_2d.dtype)
    bias = packed.bias.to(x_2d.dtype) if packed.bias is not None else None
    out = torch.nn.functional.linear(x_2d, w_dequant, bias)
    return out.reshape(*orig_shape, packed.out_features)


def quantize_and_pack_nbit_cpu_lut(
    weight: torch.Tensor,
    nbits: int = 2,
    group_size: int = 64,
    ternary: bool = False,
    n_tile: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, int, int]:
    """Quantize FP32/FP16 weight [N, K] into general b-bit (b in {1,2,3,4}) T-MAC bit-serial LUT format.

    Unified affine representation:
        w_deq = scale * q + zero,   q in {0, ..., 2^nbits - 1}
        - nbits == 1: binary q in {0, 1}, scale = 2*alpha, zero = -alpha => {-alpha, +alpha}
        - ternary=True (requires nbits=2): q in {0, 1, 2}, scale = alpha, zero = -alpha => {-alpha, 0, +alpha}
        - nbits in {2, 3, 4} (asymmetric): q in {0..2^b - 1}, scale = (max-min)/(2^b-1), zero = min

    Returns:
        bitserial_q: uint8 [num_n_tiles, num_groups, group_size // 4, nbits, 16]
        scales_tgn:  float32 [num_n_tiles, num_groups, 32]
        zeros_tgn:   float32 [num_n_tiles, num_groups, 32]
        w_dequant:   torch.float32 [N, K] exact dequantized reference weight
        n_pad:       padded N (multiple of 32)
        k_pad:       padded K (multiple of group_size)
    """
    if nbits not in (1, 2, 3, 4):
        raise ValueError(f"nbits must be in {{1, 2, 3, 4}}, got {nbits}")
    if ternary and nbits != 2:
        raise ValueError("ternary mode uses 2 bit-planes (nbits=2).")
    if group_size <= 0 or group_size % 4 != 0:
        raise ValueError(f"group_size must be a positive multiple of 4, got {group_size}")

    n, k = weight.shape
    w_nk = weight.detach().cpu().to(torch.float32)
    k_pad = _pad_k_multiple(k, group_size)
    n_pad = _pad_k_multiple(n, n_tile)
    num_groups = k_pad // group_size
    num_n_tiles = n_pad // n_tile
    subblocks = group_size // 4

    if k_pad != k:
        w_nk_pad = torch.nn.functional.pad(w_nk, (0, k_pad - k), value=0.0)
    else:
        w_nk_pad = w_nk

    w_g = w_nk_pad.view(n, num_groups, group_size)

    if nbits == 1:
        # 1-bit bipolar {-alpha, +alpha} mapped to q in {0, 1} via w = (2*alpha)*q + (-alpha)
        alpha = w_g.abs().mean(dim=2)  # [N, num_groups]
        q_g = (w_g >= 0).to(torch.uint8)
        scales_ng = (2.0 * alpha)
        zeros_ng = -alpha
    elif ternary:
        alpha = w_g.abs().mean(dim=2)
        safe_a = torch.where(alpha > 1e-8, alpha, torch.ones_like(alpha))
        t_g = torch.round(w_g / safe_a[:, :, None]).clamp(-1, 1)
        t_g = torch.where(alpha[:, :, None] > 1e-8, t_g, torch.zeros_like(t_g))
        q_g = (t_g + 1).to(torch.uint8)
        scales_ng = alpha
        zeros_ng = -alpha
    else:
        qmax = float((1 << nbits) - 1)
        w_min = w_g.amin(dim=2)
        w_max = w_g.amax(dim=2)
        scale = (w_max - w_min) / qmax
        safe_s = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
        q_g = torch.round((w_g - w_min[:, :, None]) / safe_s[:, :, None]).clamp(0, qmax)
        q_g = torch.where(scale[:, :, None] > 1e-8, q_g, torch.zeros_like(q_g)).to(torch.uint8)
        scales_ng = scale
        zeros_ng = w_min

    # Compute exact dequantized FP32 reference before padding N
    w_deq_pad = q_g.to(torch.float32) * scales_ng[:, :, None] + zeros_ng[:, :, None]
    w_dequant = w_deq_pad.view(n, k_pad)[:, :k].contiguous()

    q_nk = q_g.view(n, k_pad).numpy()
    scales_np = scales_ng.numpy()
    zeros_np = zeros_ng.numpy()

    if n_pad != n:
        q_nk = np.pad(q_nk, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0)
        scales_np = np.pad(scales_np, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0.0)
        zeros_np = np.pad(zeros_np, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0.0)

    scales_tgn = np.ascontiguousarray(
        np.transpose(scales_np.reshape(num_n_tiles, n_tile, num_groups), (0, 2, 1)),
        dtype=np.float32,
    )
    zeros_tgn = np.ascontiguousarray(
        np.transpose(zeros_np.reshape(num_n_tiles, n_tile, num_groups), (0, 2, 1)),
        dtype=np.float32,
    )

    # Pack each bit-plane p in 0..nbits-1 into 4-bit nibbles (2 output rows per byte)
    q_view = q_nk.reshape(num_n_tiles, 2, 16, num_groups, subblocks, 4)
    planes = []
    for p in range(nbits):
        bp = (q_view >> p) & 0x1
        nib = (bp[..., 0] | (bp[..., 1] << 1) | (bp[..., 2] << 2) | (bp[..., 3] << 3)).astype(np.uint8)
        byte_p = nib[:, 0, :, :, :] | (nib[:, 1, :, :, :] << 4)  # [tiles, 16, groups, subblocks]
        planes.append(byte_p)

    stacked = np.stack(planes, axis=-1)  # [tiles, 16, groups, subblocks, nbits]
    bitserial_q = np.ascontiguousarray(
        np.transpose(stacked, (0, 2, 3, 4, 1)), dtype=np.uint8
    )
    return bitserial_q, scales_tgn, zeros_tgn, w_dequant, n_pad, k_pad


def pack_bitserial_for_cpu_lut(
    packed: PackedW2Tensor,
    n_tile: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Repack PackedW2Tensor into T-MAC-style bit-serial g=4 LUT format for C++ AVX2/NEON.

    Output arrays (all contiguous NumPy arrays ready for C/C++ pointers):
        bitserial_q: uint8 [n_padded // n_tile, num_groups, group_size // 4, 2, n_tile // 2]
            - For each output tile of `n_tile` (=32) rows, group `g`, 4-weight sub-block `sb`,
              and bit-plane `p in {0, 1}`:
              byte[r] = low_nibble(row r) | (high_nibble(row r + 16) << 4), r in 0..15
              where each 4-bit nibble encodes (b[k0] | b[k1]<<1 | b[k2]<<2 | b[k3]<<3).
        scales_ng:   float32 [n_padded, num_groups]
        zeros_ng:    float32 [n_padded, num_groups]
        n_padded:    N padded up to a multiple of n_tile (32)
        k_padded:    K padded up to a multiple of group_size
    """
    if n_tile != 32:
        raise ValueError("CPU LUT kernel expects n_tile=32 (two 128-bit PSHUFB lanes).")

    q_kn = unpack_uint2_weights(packed.qweight).cpu().numpy()  # [K_pad, N]
    k_pad, n = q_kn.shape
    g = packed.group_size
    num_groups = k_pad // g

    # Transpose to [N, K_pad] and pad N to multiple of 32
    q_nk = q_kn.T  # [N, K_pad]
    n_pad = _pad_k_multiple(n, n_tile)
    if n_pad != n:
        q_nk = np.pad(q_nk, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0)

    # Pad scales and zeros to [num_n_tiles, num_groups, 32] float32 for contiguous SIMD loads
    scales_ng = packed.scales.detach().cpu().to(torch.float32).numpy().T  # [N, num_groups]
    zeros_ng = packed.zeros.detach().cpu().to(torch.float32).numpy().T  # [N, num_groups]
    if n_pad != n:
        scales_ng = np.pad(scales_ng, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0.0)
        zeros_ng = np.pad(zeros_ng, ((0, n_pad - n), (0, 0)), mode="constant", constant_values=0.0)

    num_n_tiles = n_pad // n_tile
    scales_tgn = np.ascontiguousarray(
        np.transpose(scales_ng.reshape(num_n_tiles, n_tile, num_groups), (0, 2, 1)),
        dtype=np.float32,
    )
    zeros_tgn = np.ascontiguousarray(
        np.transpose(zeros_ng.reshape(num_n_tiles, n_tile, num_groups), (0, 2, 1)),
        dtype=np.float32,
    )

    # Reshape q_nk into [num_n_tiles, 2, 16, num_groups, group_size // 4, 4]
    subblocks = g // 4
    q_view = q_nk.reshape(num_n_tiles, 2, 16, num_groups, subblocks, 4)

    # Extract bit-plane 0 (LSB) and bit-plane 1 (MSB)
    b0 = q_view & 0x1
    b1 = (q_view >> 1) & 0x1

    # Pack 4 consecutive K-bits into a 4-bit nibble: [num_n_tiles, 2, 16, num_groups, subblocks]
    nibble_b0 = (
        b0[..., 0] | (b0[..., 1] << 1) | (b0[..., 2] << 2) | (b0[..., 3] << 3)
    ).astype(np.uint8)
    nibble_b1 = (
        b1[..., 0] | (b1[..., 1] << 1) | (b1[..., 2] << 2) | (b1[..., 3] << 3)
    ).astype(np.uint8)

    # Combine low-16 rows (index 0) and high-16 rows (index 1) into 1 byte
    byte_b0 = nibble_b0[:, 0, :, :, :] | (nibble_b0[:, 1, :, :, :] << 4)  # [tiles, 16, groups, subblocks]
    byte_b1 = nibble_b1[:, 0, :, :, :] | (nibble_b1[:, 1, :, :, :] << 4)  # [tiles, 16, groups, subblocks]

    # Stack bit-planes and transpose to [num_n_tiles, num_groups, subblocks, 2, 16]
    stacked = np.stack([byte_b0, byte_b1], axis=-1)  # [tiles, 16, groups, subblocks, 2]
    bitserial_q = np.ascontiguousarray(
        np.transpose(stacked, (0, 2, 3, 4, 1)), dtype=np.uint8
    )

    return bitserial_q, scales_tgn, zeros_tgn, n_pad, k_pad
