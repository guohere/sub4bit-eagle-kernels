"""Numerical correctness & edge-shape unit tests for sub4bit-eagle-kernels.

Runs cleanly with either `pytest` or `python -m unittest tests/test_correctness.py`.
GPU Triton tests run automatically when CUDA + Triton are available and skip cleanly on CPU.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.cpu_lut import (
    CPULutLinear,
    build_cpu_lut_lib,
    cpu_naive_unpack_gemv,
    get_cpu_lut_isa,
    prepare_naive_unpack_weights,
)
from kernels.triton_w2a16 import (
    HAS_TRITON,
    W2A16Linear,
    triton_w2a16_gemm,
    triton_w2a16_linear,
    triton_w2a16_splitk_gemv,
)
from models.eagle3_draft_bench import Eagle3DraftBlock, Eagle3DraftConfig
from packing.pack_2bit import (
    dequantize_w2a16,
    pack_uint2_weights,
    quantize_and_pack_ternary,
    quantize_and_pack_w2a16,
    unfused_w2a16_linear,
    unpack_uint2_weights,
)

HAS_CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON


class TestBitPacking(unittest.TestCase):
    def test_uint2_pack_unpack_roundtrip_aligned_and_odd(self):
        torch.manual_seed(0)
        for k, n in [(64, 32), (128, 128), (137, 73), (5, 19)]:
            q = torch.randint(0, 4, (k, n), dtype=torch.uint8)
            packed = pack_uint2_weights(q)
            self.assertEqual(packed.dtype, torch.uint8)
            self.assertEqual(packed.shape[1], n)
            unpacked = unpack_uint2_weights(packed, in_features=k)
            self.assertTrue(torch.equal(q, unpacked), f"Mismatch for shape {(k, n)}")

    def test_w2a16_effective_bpw_and_constant_group(self):
        w = torch.randn((128, 256)) * 0.1
        w[0, :64] = 0.25  # constant group edge case
        packed = quantize_and_pack_w2a16(w, group_size=64)
        # 2 bits/weight + (16+16)/64 = 2.5 bpw
        self.assertAlmostEqual(packed.effective_bpw, 2.5, places=3)
        w_deq = dequantize_w2a16(packed, dtype=torch.float32)
        self.assertEqual(w_deq.shape, w.shape)
        self.assertTrue(torch.allclose(w_deq[0, :64], torch.full((64,), 0.25), atol=1e-3))

    def test_ternary_levels_exact(self):
        torch.manual_seed(1)
        w = torch.randn((96, 192)) * 0.2
        packed = quantize_and_pack_ternary(w, group_size=64)
        self.assertEqual(packed.mode, "ternary")
        q = unpack_uint2_weights(packed.qweight, in_features=192)
        self.assertLessEqual(int(q.max().item()), 2)
        w_deq = dequantize_w2a16(packed, dtype=torch.float32)
        # Every group has at most 3 distinct values: {-alpha, 0, +alpha}
        for n_idx in range(0, 96, 13):
            uniq = torch.unique(w_deq[n_idx, :64])
            self.assertLessEqual(uniq.numel(), 3)


class TestCPULutKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_cpu_lut_lib()
        cls.isa = get_cpu_lut_isa()

    def test_cpu_lut_accuracy_uint2_and_ternary(self):
        torch.manual_seed(123)
        cases = [
            (1, 256, 256, 64, "uint2", False),
            (4, 512, 256, 128, "uint2", True),
            (1, 256, 384, 64, "ternary", False),
            (3, 192, 128, 32, "ternary", True),
            # Odd / unaligned shapes (not multiples of 32 or group_size)
            (2, 73, 137, 64, "uint2", True),
            (1, 95, 197, 64, "ternary", False),
        ]
        for M, N, K, g, mode, use_bias in cases:
            w = torch.randn((N, K), dtype=torch.float32) * 0.05
            bias = torch.randn((N,), dtype=torch.float32) * 0.02 if use_bias else None
            packed = (
                quantize_and_pack_ternary(w, group_size=g, bias=bias)
                if mode == "ternary"
                else quantize_and_pack_w2a16(w, group_size=g, bias=bias)
            )
            x = torch.randn((M, K), dtype=torch.float32)
            ref = unfused_w2a16_linear(x, packed)

            runner = CPULutLinear.from_packed(packed)
            out = runner(x)
            self.assertEqual(out.shape, ref.shape)

            cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
            rel_err = (out - ref).norm().item() / (ref.norm().item() + 1e-8)
            self.assertGreater(cos, 0.999, f"Low cosine {cos} for {(M, N, K, g, mode)}")
            self.assertLess(rel_err, 0.035, f"High rel_err {rel_err} for {(M, N, K, g, mode)}")

    def test_cpu_lut_multibit_and_batched_weight_stationary(self):
        torch.manual_seed(2026)
        for nbits in (1, 2, 3, 4):
            for M, N, K, g in [(1, 256, 256, 64), (7, 192, 256, 128), (5, 73, 137, 64)]:
                w = torch.randn((N, K), dtype=torch.float32) * 0.05
                bias = torch.randn((N,), dtype=torch.float32) * 0.01
                runner, w_deq = CPULutLinear.from_float(w, nbits=nbits, group_size=g, bias=bias)
                x = torch.randn((M, K), dtype=torch.float32)
                ref = F.linear(x, w_deq, bias)
                out = runner(x)
                self.assertEqual(out.shape, ref.shape)
                cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
                self.assertGreater(cos, 0.999, f"Low cosine {cos} for nbits={nbits}, shape={(M, N, K, g)}")

    def test_cpu_lut_exact_bitwise_batch_invariance(self):
        """Guarantees greedy speculative decoding losslessness: M=1 decode == row 0 of M=5 verify bit-for-bit."""
        torch.manual_seed(65)
        w = torch.randn((256, 256), dtype=torch.float32) * 0.05
        bias = torch.randn((256,), dtype=torch.float32) * 0.01
        for nbits in (1, 2, 3, 4):
            runner, _ = CPULutLinear.from_float(w, nbits=nbits, group_size=64, bias=bias)
            x_chain = torch.randn((5, 256), dtype=torch.float32)
            # Inject large outlier into companion tokens 1..4 to verify row 0 is completely isolated
            x_chain[1:, 0] *= 10.0
            y_single = runner(x_chain[:1])[0]
            y_chain = runner(x_chain)[0]
            self.assertTrue(
                torch.equal(y_single, y_chain),
                f"Expected exact 0.0 bitwise invariance for nbits={nbits}, got max diff {(y_single - y_chain).abs().max().item()}",
            )

    def test_cpu_naive_unpack_exact(self):
        torch.manual_seed(7)
        w = torch.randn((73, 137), dtype=torch.float32) * 0.05
        packed = quantize_and_pack_w2a16(w, group_size=64)
        x = torch.randn((2, 137), dtype=torch.float32)
        ref = unfused_w2a16_linear(x, packed).numpy()

        q_nk, s_ng, z_ng, k_pad = prepare_naive_unpack_weights(packed)
        out = cpu_naive_unpack_gemv(x.numpy(), q_nk, s_ng, z_ng, 137, k_pad, 64)
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


class TestEagle3DraftBlock(unittest.TestCase):
    def test_eagle3_draft_block_cpu_dropin(self):
        torch.manual_seed(42)
        small_cfg = Eagle3DraftConfig(
            name="TinyTest",
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            fusion_mult=2,
        )
        block_ref = Eagle3DraftBlock(small_cfg).eval()
        block_lut = Eagle3DraftBlock(small_cfg).eval()
        block_lut.load_state_dict(block_ref.state_dict())

        block_ref.quantize_linears(group_size=64, mode="uint2", backend="unfused")
        block_lut.quantize_linears(group_size=64, mode="uint2", backend="cpu_lut")

        x = torch.randn((1, 4, 256))
        k_cache = torch.randn((1, 2, 16, 32))
        v_cache = torch.randn((1, 2, 16, 32))

        y_ref = block_ref(x, k_cache, v_cache)
        y_lut = block_lut(x, k_cache, v_cache)
        self.assertEqual(y_lut.shape, (1, 4, 128))
        cos = F.cosine_similarity(y_lut.flatten(), y_ref.flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)


@unittest.skipUnless(HAS_CUDA_TRITON, "Requires CUDA GPU and Triton installed")
class TestTritonW2A16Kernels(unittest.TestCase):
    def test_triton_gemm_and_splitk_equivalence(self):
        torch.manual_seed(99)
        cases = [
            (1, 2048, 2048, 64, "uint2", False),
            (4, 6144, 2048, 64, "uint2", True),
            (8, 2048, 4096, 128, "ternary", False),
            (32, 1024, 512, 64, "uint2", False),
            (64, 512, 1024, 32, "ternary", True),
            # Odd / unaligned shapes
            (1, 73, 137, 64, "uint2", False),
            (5, 195, 311, 64, "ternary", True),
        ]
        for M, N, K, g, mode, use_bias in cases:
            w = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.05
            bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.02 if use_bias else None
            packed = (
                quantize_and_pack_ternary(w, group_size=g, bias=bias)
                if mode == "ternary"
                else quantize_and_pack_w2a16(w, group_size=g, bias=bias)
            ).to("cuda")
            x = torch.randn((M, K), device="cuda", dtype=torch.float16)

            ref = unfused_w2a16_linear(x, packed).float()
            out_gemm = triton_w2a16_gemm(x, packed).float()
            out_splitk = triton_w2a16_splitk_gemv(x, packed).float()
            out_auto = triton_w2a16_linear(x, packed).float()

            for name, out in [("gemm", out_gemm), ("splitk", out_splitk), ("auto", out_auto)]:
                cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
                max_err = (out - ref).abs().max().item()
                self.assertGreater(cos, 0.9995, f"{name} low cosine {cos} for {(M, N, K, g, mode)}")
                self.assertLess(max_err, 5e-2, f"{name} high max_err {max_err} for {(M, N, K, g, mode)}")

    def test_w2a16_linear_module_cuda(self):
        lin = nn.Linear(1024, 512, bias=True).cuda().half()
        w2 = W2A16Linear.from_linear(lin, group_size=64, mode="uint2", backend="triton")
        x = torch.randn((4, 1024), device="cuda", dtype=torch.float16)
        out_tri = w2(x).float()
        w2.backend = "unfused"
        out_ref = w2(x).float()
        self.assertGreater(F.cosine_similarity(out_tri.flatten(), out_ref.flatten(), dim=0).item(), 0.9995)


if __name__ == "__main__":
    unittest.main()
