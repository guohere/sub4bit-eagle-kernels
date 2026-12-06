"""Standalone 1-Layer EAGLE-3 Speculative Draft Decoder Block & Latency Benchmark.

Implements the canonical 1-layer EAGLE-3 draft architecture:
    1. Feature-fusion projection `fc`: Linear(2 * H -> H) fusing target hidden states & embeddings
    2. Pre-Norm GQA Self-Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) with static KV cache
    3. Pre-Norm SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`)

Allows drop-in comparison of FP16/FP32 PyTorch vs. Unfused W2A16 vs. Fused Triton W2A16
(with Split-K for M=1/4) vs. C++17 AVX2/NEON Bit-Serial LUT on realistic Qwen3-1.7B and
Llama-3.2-1B draft layer shapes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.triton_w2a16 import HAS_TRITON, W2A16Linear
from packing.pack_2bit import QuantMode


@dataclass(frozen=True)
class Eagle3DraftConfig:
    name: str
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    fusion_mult: int = 2  # EAGLE-3 fuses [token_emb, hidden_state] -> 2*H (or 3*H multi-layer)
    rms_norm_eps: float = 1e-6


PRESET_CONFIGS: Dict[str, Eagle3DraftConfig] = {
    "qwen3-1.7b": Eagle3DraftConfig(
        name="Qwen3-1.7B EAGLE-3 Draft",
        hidden_size=2048,
        intermediate_size=6144,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        fusion_mult=2,
    ),
    "llama3.2-1b": Eagle3DraftConfig(
        name="Llama-3.2-1B EAGLE-3 Draft",
        hidden_size=2048,
        intermediate_size=8192,
        num_heads=32,
        num_kv_heads=8,
        head_dim=64,
        fusion_mult=2,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


class Eagle3DraftBlock(nn.Module):
    """Single-layer EAGLE-3 speculative draft block supporting FP16/FP32 and W2A16 backends."""

    def __init__(self, cfg: Eagle3DraftConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        q_dim = cfg.num_heads * cfg.head_dim

        # EAGLE-3 input fusion projection
        self.fc = nn.Linear(cfg.fusion_mult * h, h, bias=False)

        # Attention projections (GQA)
        self.input_layernorm = RMSNorm(h, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(h, q_dim, bias=False)
        self.k_proj = nn.Linear(h, kv_dim, bias=False)
        self.v_proj = nn.Linear(h, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, h, bias=False)

        # SwiGLU MLP projections
        self.post_attention_layernorm = RMSNorm(h, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, h, bias=False)

    def quantize_linears(
        self,
        group_size: int = 64,
        mode: QuantMode = "uint2",
        backend: str = "auto",
    ) -> "Eagle3DraftBlock":
        """Replace all 8 projection Linear layers with W2A16Linear in-place."""
        linear_names = [
            "fc",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        for name in linear_names:
            mod = getattr(self, name)
            if isinstance(mod, nn.Linear):
                setattr(
                    self,
                    name,
                    W2A16Linear.from_linear(mod, group_size=group_size, mode=mode, backend=backend),
                )
            elif isinstance(mod, W2A16Linear):
                mod.backend = backend
        return self

    def weight_memory_bytes(self) -> int:
        total = 0
        for mod in self.modules():
            if isinstance(mod, W2A16Linear):
                total += mod.as_packed().nbytes
            elif isinstance(mod, nn.Linear):
                total += mod.weight.numel() * mod.weight.element_size()
        return total

    @torch.no_grad()
    def forward(
        self,
        fused_input: torch.Tensor,
        k_cache: Optional[torch.Tensor] = None,
        v_cache: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one speculative draft step.

        Args:
            fused_input: [B, S, fusion_mult * H] (e.g., B=1, S=1 for decode or S=4 for draft tree)
            k_cache: Optional [B, num_kv_heads, past_len, head_dim]
            v_cache: Optional [B, num_kv_heads, past_len, head_dim]
        """
        bsz, seq_len, _ = fused_input.shape
        cfg = self.cfg

        # 1. EAGLE-3 feature fusion
        h = self.fc(fused_input)

        # 2. GQA Self-Attention
        normed = self.input_layernorm(h)
        q = self.q_proj(normed).view(bsz, seq_len, cfg.num_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(bsz, seq_len, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)

        if k_cache is not None and v_cache is not None:
            k_full = torch.cat([k_cache, k], dim=2)
            v_full = torch.cat([v_cache, v], dim=2)
        else:
            k_full, v_full = k, v

        # Expand KV heads to match Q heads for SDPA
        if cfg.num_kv_heads != cfg.num_heads:
            repeat = cfg.num_heads // cfg.num_kv_heads
            k_full = k_full.repeat_interleave(repeat, dim=1)
            v_full = v_full.repeat_interleave(repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=(k_cache is None and seq_len > 1))
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, cfg.num_heads * cfg.head_dim)
        h = h + self.o_proj(attn_out)

        # 3. SwiGLU MLP
        mlp_in = self.post_attention_layernorm(h)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in))
        return h + mlp_out


def _time_fn(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


def benchmark_eagle3_draft(
    preset: str = "qwen3-1.7b",
    device_str: str = "auto",
    group_size: int = 64,
    mode: QuantMode = "uint2",
    past_len: int = 256,
    batch_tokens: List[int] = (1, 4),
    warmup: int = 10,
    iters: int = 50,
) -> Dict:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    cfg = PRESET_CONFIGS[preset]
    torch.manual_seed(0)

    base_block = Eagle3DraftBlock(cfg).to(device=device, dtype=dtype).eval()
    base_bytes = base_block.weight_memory_bytes()

    # Build quantized variants from the exact same weights
    if device.type == "cuda":
        backends = ["fp16", "unfused"]
        if HAS_TRITON:
            backends.extend(["triton_gemm", "triton"])
    else:
        backends = ["fp32", "unfused"]
        try:
            from kernels.cpu_lut import build_cpu_lut_lib

            build_cpu_lut_lib()
            backends.append("cpu_lut")
        except Exception:
            pass

    models: Dict[str, Eagle3DraftBlock] = {}
    for b in backends:
        if b in ("fp16", "fp32"):
            models[b] = base_block
        else:
            clone = Eagle3DraftBlock(cfg).to(device=device, dtype=dtype).eval()
            clone.load_state_dict(base_block.state_dict())
            clone.quantize_linears(group_size=group_size, mode=mode, backend=b)
            models[b] = clone

    results = {
        "preset": preset,
        "config": asdict(cfg),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "quant_mode": mode,
        "group_size": group_size,
        "past_kv_len": past_len,
        "fp_weight_mb": round(base_bytes / 1e6, 3),
        "w2_weight_mb": round(models["unfused"].weight_memory_bytes() / 1e6, 3),
        "compression_ratio": round(base_bytes / models["unfused"].weight_memory_bytes(), 2),
        "runs": [],
    }

    print(f"\n=== 1-Layer {cfg.name} Benchmark ({results['device']}) ===")
    print(
        f"Mode: {mode} (G={group_size}) | Weight size: {results['fp_weight_mb']:.2f} MB -> "
        f"{results['w2_weight_mb']:.2f} MB ({results['compression_ratio']:.2f}x smaller)"
    )

    for m_tok in batch_tokens:
        x = torch.randn((1, m_tok, cfg.fusion_mult * cfg.hidden_size), device=device, dtype=dtype)
        k_cache = torch.randn((1, cfg.num_kv_heads, past_len, cfg.head_dim), device=device, dtype=dtype)
        v_cache = torch.randn((1, cfg.num_kv_heads, past_len, cfg.head_dim), device=device, dtype=dtype)

        ref_q_out = models["unfused"](x, k_cache, v_cache).float()
        row = {"M": m_tok, "latencies_ms": {}, "cosine_vs_qref": {}}

        print(f"\n  [Draft step M = {m_tok} token(s), past KV = {past_len}]")
        base_ms = None
        for b in backends:
            mod = models[b]
            out = mod(x, k_cache, v_cache).float()
            cos = F.cosine_similarity(out.flatten(), ref_q_out.flatten(), dim=0).item()
            ms = _time_fn(lambda: mod(x, k_cache, v_cache), device, warmup=warmup, iters=iters)
            if base_ms is None:
                base_ms = ms
            row["latencies_ms"][b] = round(ms, 4)
            row["cosine_vs_qref"][b] = round(cos, 6)
            print(f"    {b:14s}: {ms:7.3f} ms  ({base_ms / ms:5.2f}x vs {backends[0]})  cos_vs_qref={cos:.6f}")

        results["runs"].append(row)

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark 1-layer EAGLE-3 draft block.")
    parser.add_argument("--preset", choices=list(PRESET_CONFIGS.keys()), default="qwen3-1.7b")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--mode", choices=["uint2", "ternary"], default="uint2")
    parser.add_argument("--past-len", type=int, default=256)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    res = benchmark_eagle3_draft(
        preset=args.preset,
        device_str=args.device,
        group_size=args.group_size,
        mode=args.mode,
        past_len=args.past_len,
        iters=args.iters,
    )
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
