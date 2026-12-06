"""Sub-4-bit bit-packing and reference dequantization utilities."""

from .pack_2bit import (
    PackedW2Tensor,
    pack_uint2_weights,
    unpack_uint2_weights,
    quantize_and_pack_w2a16,
    quantize_and_pack_ternary,
    dequantize_w2a16,
    unfused_w2a16_linear,
    pack_bitserial_for_cpu_lut,
    quantize_and_pack_nbit_cpu_lut,
)

__all__ = [
    "PackedW2Tensor",
    "pack_uint2_weights",
    "unpack_uint2_weights",
    "quantize_and_pack_w2a16",
    "quantize_and_pack_ternary",
    "dequantize_w2a16",
    "unfused_w2a16_linear",
    "pack_bitserial_for_cpu_lut",
    "quantize_and_pack_nbit_cpu_lut",
]
