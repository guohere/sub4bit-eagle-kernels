"""GPU (Triton) and CPU (C++17 AVX2/NEON LUT) sub-4-bit inference kernels."""

from .triton_w2a16 import (
    HAS_TRITON,
    triton_w2a16_linear,
    triton_w2a16_gemm,
    triton_w2a16_splitk_gemv,
    W2A16Linear,
)

__all__ = [
    "HAS_TRITON",
    "triton_w2a16_linear",
    "triton_w2a16_gemm",
    "triton_w2a16_splitk_gemv",
    "W2A16Linear",
]
