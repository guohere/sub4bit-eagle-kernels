"""Python ctypes wrapper and auto-builder for the C++17 AVX2/NEON bit-serial LUT kernel."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from packing.pack_2bit import (
    PackedW2Tensor,
    pack_bitserial_for_cpu_lut,
    quantize_and_pack_nbit_cpu_lut,
    unpack_uint2_weights,
)

_KERNELS_DIR = Path(__file__).resolve().parent
_CPP_SRC = _KERNELS_DIR / "cpu_lut_2bit.cpp"
_LIB_EXT = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
_LIB_PATH = _KERNELS_DIR / f"libcpu_lut_2bit{_LIB_EXT}"

_CACHED_LIB: Optional[ctypes.CDLL] = None


def build_cpu_lut_lib(force: bool = False, enable_openmp: bool = True) -> Path:
    """Compile cpu_lut_2bit.cpp into a native shared library with AVX2/NEON SIMD."""
    if _LIB_PATH.exists() and not force:
        if _LIB_PATH.stat().st_mtime >= _CPP_SRC.stat().st_mtime:
            return _LIB_PATH

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++17 compiler (g++ or clang++) found on PATH.")

    cmd = [compiler, "-O3", "-std=c++17", "-march=native", "-shared"]
    if platform.system() != "Windows":
        cmd.append("-fPIC")
    else:
        cmd.extend(["-static-libgcc", "-static-libstdc++"])

    if enable_openmp and platform.system() != "Darwin":
        cmd.append("-fopenmp")

    cmd.extend([str(_CPP_SRC), "-o", str(_LIB_PATH)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and enable_openmp:
        # Retry without OpenMP if libgomp is unavailable on the host toolchain
        cmd = [c for c in cmd if c != "-fopenmp"]
        res = subprocess.run(cmd, capture_output=True, text=True)

    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile {_CPP_SRC}:\n{res.stderr}")
    return _LIB_PATH


def _load_lib(auto_build: bool = True) -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    if not _LIB_PATH.exists():
        if not auto_build:
            raise FileNotFoundError(f"Compiled library not found at {_LIB_PATH}")
        build_cpu_lut_lib()

    # On Windows, ensure MinGW runtime dir (for libgomp) is in DLL search path
    if platform.system() == "Windows":
        gxx = shutil.which("g++")
        if gxx:
            mingw_bin = str(Path(gxx).resolve().parent)
            if os.path.isdir(mingw_bin):
                os.add_dll_directory(mingw_bin)

    lib = ctypes.CDLL(str(_LIB_PATH))

    lib.cpu_lut_get_isa.argtypes = []
    lib.cpu_lut_get_isa.restype = ctypes.c_char_p

    lib.cpu_lut_set_num_threads.argtypes = [ctypes.c_int]
    lib.cpu_lut_set_num_threads.restype = None

    lib.cpu_lut_get_max_threads.argtypes = []
    lib.cpu_lut_get_max_threads.restype = ctypes.c_int

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.cpu_lut_gemm_nbit.argtypes = [
        c_f32_p,  # x
        c_u8_p,   # bitserial_q
        c_f32_p,  # scales_tgn
        c_f32_p,  # zeros_tgn
        c_f32_p,  # bias (nullable)
        c_f32_p,  # out
        ctypes.c_int,  # M
        ctypes.c_int,  # N
        ctypes.c_int,  # N_pad
        ctypes.c_int,  # K
        ctypes.c_int,  # K_pad
        ctypes.c_int,  # group_size
        ctypes.c_int,  # nbits
    ]
    lib.cpu_lut_gemm_nbit.restype = None

    lib.cpu_lut_gemv_w2.argtypes = [
        c_f32_p,  # x
        c_u8_p,   # bitserial_q
        c_f32_p,  # scales_tgn
        c_f32_p,  # zeros_tgn
        c_f32_p,  # bias (nullable)
        c_f32_p,  # out
        ctypes.c_int,  # M
        ctypes.c_int,  # N
        ctypes.c_int,  # N_pad
        ctypes.c_int,  # K
        ctypes.c_int,  # K_pad
        ctypes.c_int,  # group_size
    ]
    lib.cpu_lut_gemv_w2.restype = None

    lib.cpu_naive_unpack_gemv_w2.argtypes = [
        c_f32_p,  # x
        c_u8_p,   # qweight_nk
        c_f32_p,  # scales_ng
        c_f32_p,  # zeros_ng
        c_f32_p,  # out
        ctypes.c_int,  # M
        ctypes.c_int,  # N
        ctypes.c_int,  # K
        ctypes.c_int,  # K_pad
        ctypes.c_int,  # group_size
    ]
    lib.cpu_naive_unpack_gemv_w2.restype = None

    lib.cpu_fp32_gemv.argtypes = [
        c_f32_p,  # x
        c_f32_p,  # w
        c_f32_p,  # out
        ctypes.c_int,  # M
        ctypes.c_int,  # N
        ctypes.c_int,  # K
    ]
    lib.cpu_fp32_gemv.restype = None

    _CACHED_LIB = lib
    return lib


def is_cpu_lut_available() -> bool:
    try:
        _load_lib(auto_build=False)
        return True
    except Exception:
        return False


def get_cpu_lut_isa() -> str:
    lib = _load_lib(auto_build=True)
    return lib.cpu_lut_get_isa().decode("utf-8")


def set_cpu_num_threads(num_threads: int) -> None:
    """Set OpenMP thread count for the C++ LUT kernel (e.g., 1, 2, 4 to mimic edge CPUs)."""
    lib = _load_lib(auto_build=True)
    lib.cpu_lut_set_num_threads(int(num_threads))


def get_cpu_max_threads() -> int:
    lib = _load_lib(auto_build=True)
    return int(lib.cpu_lut_get_max_threads())


class CPULutLinear:
    """Compiled C++17 AVX2/NEON multi-bit (1/2/3/4-bit) bit-serial LUT linear runner."""

    def __init__(
        self,
        bitserial_q: np.ndarray,
        scales_tgn: np.ndarray,
        zeros_tgn: np.ndarray,
        bias: Optional[np.ndarray],
        in_features: int,
        out_features: int,
        n_pad: int,
        k_pad: int,
        group_size: int,
        nbits: int = 2,
    ) -> None:
        self.lib = _load_lib(auto_build=True)
        self.bitserial_q = np.ascontiguousarray(bitserial_q, dtype=np.uint8)
        self.scales_tgn = np.ascontiguousarray(scales_tgn, dtype=np.float32)
        self.zeros_tgn = np.ascontiguousarray(zeros_tgn, dtype=np.float32)
        self.bias = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None
        self.in_features = in_features
        self.out_features = out_features
        self.n_pad = n_pad
        self.k_pad = k_pad
        self.group_size = group_size
        self.nbits = nbits

        # Cache ctypes pointers to avoid per-call Python overhead
        self._q_ptr = self.bitserial_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._s_ptr = self.scales_tgn.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._z_ptr = self.zeros_tgn.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._b_ptr = (
            self.bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if self.bias is not None
            else ctypes.POINTER(ctypes.c_float)()
        )

    @classmethod
    def from_packed(cls, packed: PackedW2Tensor) -> "CPULutLinear":
        bitserial_q, scales_tgn, zeros_tgn, n_pad, k_pad = pack_bitserial_for_cpu_lut(packed)
        bias_np = packed.bias.detach().cpu().to(torch.float32).numpy() if packed.bias is not None else None
        return cls(
            bitserial_q=bitserial_q,
            scales_tgn=scales_tgn,
            zeros_tgn=zeros_tgn,
            bias=bias_np,
            in_features=packed.in_features,
            out_features=packed.out_features,
            n_pad=n_pad,
            k_pad=k_pad,
            group_size=packed.group_size,
            nbits=2,
        )

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        nbits: int = 2,
        group_size: int = 64,
        ternary: bool = False,
        bias: Optional[torch.Tensor] = None,
    ) -> tuple["CPULutLinear", torch.Tensor]:
        """Quantize float weight [N, K] into b-bit (1/2/3/4) LUT runner and return (runner, w_dequant)."""
        bitserial_q, scales_tgn, zeros_tgn, w_deq, n_pad, k_pad = quantize_and_pack_nbit_cpu_lut(
            weight, nbits=nbits, group_size=group_size, ternary=ternary
        )
        bias_np = bias.detach().cpu().to(torch.float32).numpy() if bias is not None else None
        runner = cls(
            bitserial_q=bitserial_q,
            scales_tgn=scales_tgn,
            zeros_tgn=zeros_tgn,
            bias=bias_np,
            in_features=weight.shape[1],
            out_features=weight.shape[0],
            n_pad=n_pad,
            k_pad=k_pad,
            group_size=group_size,
            nbits=nbits,
        )
        return runner, w_deq

    @property
    def nbytes(self) -> int:
        return self.bitserial_q.nbytes + self.scales_tgn.nbytes + self.zeros_tgn.nbytes

    @property
    def effective_bpw(self) -> float:
        return (self.nbytes * 8.0) / (self.in_features * self.out_features)

    def forward_numpy(self, x_np: np.ndarray) -> np.ndarray:
        orig_shape = x_np.shape[:-1]
        x_2d = np.ascontiguousarray(x_np.reshape(-1, self.in_features), dtype=np.float32)
        m = x_2d.shape[0]
        out = np.empty((m, self.out_features), dtype=np.float32)
        self.lib.cpu_lut_gemm_nbit(
            x_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._q_ptr,
            self._s_ptr,
            self._z_ptr,
            self._b_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m,
            self.out_features,
            self.n_pad,
            self.in_features,
            self.k_pad,
            self.group_size,
            self.nbits,
        )
        return out.reshape(*orig_shape, self.out_features)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out_np = self.forward_numpy(x.detach().cpu().to(torch.float32).numpy())
        return torch.from_numpy(out_np).to(dtype=x.dtype, device=x.device)


class CPUNBitLinear(torch.nn.Module):
    """Drop-in nn.Module for mixed-precision CPU inference at nbits in {1, 2, 3, 4}."""

    def __init__(
        self,
        weight: torch.Tensor,
        nbits: int = 2,
        group_size: int = 64,
        ternary: bool = False,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.nbits = nbits
        self.group_size = group_size
        self.runner, _ = CPULutLinear.from_float(
            weight, nbits=nbits, group_size=group_size, ternary=ternary, bias=bias
        )

    @property
    def nbytes(self) -> int:
        return self.runner.nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.runner(x)


def prepare_naive_unpack_weights(packed: PackedW2Tensor):
    """Pack into row-major [N, K_pad // 4] uint8 + [N, num_groups] float32 for naive C++ unpack baseline."""
    q_kn = unpack_uint2_weights(packed.qweight).cpu().numpy()  # [K_pad, N]
    k_pad, n = q_kn.shape
    q_nk = q_kn.T  # [N, K_pad]
    q_4 = q_nk.reshape(n, k_pad // 4, 4)
    qweight_nk = np.ascontiguousarray(
        (q_4[:, :, 0] & 0x3)
        | ((q_4[:, :, 1] & 0x3) << 2)
        | ((q_4[:, :, 2] & 0x3) << 4)
        | ((q_4[:, :, 3] & 0x3) << 6),
        dtype=np.uint8,
    )
    scales_ng = np.ascontiguousarray(
        packed.scales.detach().cpu().to(torch.float32).numpy().T, dtype=np.float32
    )
    zeros_ng = np.ascontiguousarray(
        packed.zeros.detach().cpu().to(torch.float32).numpy().T, dtype=np.float32
    )
    return qweight_nk, scales_ng, zeros_ng, k_pad


def cpu_naive_unpack_gemv(
    x_np: np.ndarray,
    qweight_nk: np.ndarray,
    scales_ng: np.ndarray,
    zeros_ng: np.ndarray,
    in_features: int,
    k_pad: int,
    group_size: int,
) -> np.ndarray:
    lib = _load_lib(auto_build=True)
    x_2d = np.ascontiguousarray(x_np.reshape(-1, in_features), dtype=np.float32)
    m = x_2d.shape[0]
    n = qweight_nk.shape[0]
    out = np.empty((m, n), dtype=np.float32)
    lib.cpu_naive_unpack_gemv_w2(
        x_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        qweight_nk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        scales_ng.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        zeros_ng.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m,
        n,
        in_features,
        k_pad,
        group_size,
    )
    return out


def cpu_fp32_gemv(x_np: np.ndarray, w_nk: np.ndarray) -> np.ndarray:
    lib = _load_lib(auto_build=True)
    x_2d = np.ascontiguousarray(x_np.reshape(-1, w_nk.shape[1]), dtype=np.float32)
    w_c = np.ascontiguousarray(w_nk, dtype=np.float32)
    m, k = x_2d.shape
    n = w_c.shape[0]
    out = np.empty((m, n), dtype=np.float32)
    lib.cpu_fp32_gemv(
        x_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m,
        n,
        k,
    )
    return out
