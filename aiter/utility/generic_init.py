# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Shared benchmark/UT data-initialization -- the Python analogue of
mblas-bench ``src/generic/generic_init.h`` (``initHost``).

The AAI / MAF canonical, realistic input pattern is mblas ``norm_dist``: a
Gaussian ``N(mean=0, std=1)`` drawn in high precision, then *quantized* into
the target low-bit format with a data-derived block scale. This is less
pessimistic on power than sampling raw fp4/fp8 bit patterns uniformly and, per
the AAI data-init guidance, is the pattern to standardize on (const init is
optimistically low, full raw-random is overly pessimistic -- power is a strong
function of the zero/toggle count, which the Gaussian pattern gets right).

Two layers, mirroring the C++ file:

1. Generic, format-agnostic distributions (``generate`` + ``fill_*``), matching
   ``fill_rand_host_normal_float`` / ``_uniform`` / ``_constant`` /
   ``_trig_float``. These return a high-precision (fp32 by default) tensor and
   support the same mblas parameter syntax, e.g. ``"norm_dist"``,
   ``"norm_dist_0_1"`` (mean, std), ``"uniform_-2_2"`` (lo, hi),
   ``"constant_0.5"``, ``"trig_sin_2"`` (scaling).

2. MX/fp4 quantizers (``quant_mxfp4`` / ``quant_mxfp8`` / ``quant_nvfp4``,
   reusing the real aiter quantizers) and high-level GEMM-operand builders
   (``mxfp4_operand`` / ``nvfp4_operand`` / ``mxfp8_operand``) that take an
   ``init`` name and return the exact device tensors a GEMM kernel expects.

Usage (see op_tests/test_f4gemm.py, op_tests/test_mxfp8fp4gemm.py)::

    from aiter.utility import generic_init as ginit
    xq, xs = ginit.mxfp4_operand(M, K, init, const_nibble=0x2)   # A
    wq, ws = ginit.mxfp4_operand(N, K, init, const_nibble=0x3)   # B

Tensors are created on the current torch default device (op_tests set
``torch.set_default_device("cuda")``); pass ``device=`` to override.
"""
import torch

from . import fp4_utils

__all__ = [
    "F4E2M1_MAX",
    "F8E4M3_MAX",
    "NORM_MEAN",
    "NORM_STD",
    "generate",
    "fill_normal",
    "fill_uniform",
    "fill_constant",
    "fill_trig",
    "quant_mxfp4",
    "quant_mxfp8",
    "quant_nvfp4",
    "mxfp4_operand",
    "nvfp4_operand",
    "mxfp8_operand",
]

# --- format constants (OCP / NVIDIA) --------------------------------------
F4E2M1_MAX = 6.0     # e2m1 max normal (OCP MXFP4 / Gaurav derate)
F8E4M3_MAX = 448.0   # e4m3 max normal (nvfp4 two-level global)
E8M0_ONE = 0x7F      # e8m0 biased exponent 0 -> 2^0 = 1.0 (neutral scale)
E4M3_ONE = 0x38      # e4m3 encoding of 1.0 (exp bias 7) (neutral nvfp4 scale)

# --- mblas fill_rand_host_normal_float defaults ---------------------------
NORM_MEAN, NORM_STD = 0.0, 1.0

# init names that map onto the Gaussian norm_dist path (our realistic default).
_NORM_NAMES = {"normal_float", "norm_float", "norm_dist", "normal", "random", "rand"}
_UNIFORM_NAMES = {"uniform", "uniform_dist"}
_CONST_NAMES = {"constant", "const"}
_TRIG_NAMES = {"trig", "trig_float", "trig_sin", "trig_cos"}


# ===========================================================================
# Layer 1: generic, format-agnostic distributions (mblas fill_rand_host_*)
# ===========================================================================
def fill_normal(shape, mean=NORM_MEAN, std=NORM_STD, *, dtype=torch.float32, device=None):
    """mblas ``fill_rand_host_normal_float``: Gaussian ``N(mean, std)``."""
    return torch.randn(shape, dtype=dtype, device=device) * std + mean


def fill_uniform(shape, lo=0.0, hi=1.0, *, dtype=torch.float32, device=None):
    """mblas ``fill_rand_host_uniform``: real uniform on ``[lo, hi)``."""
    return torch.rand(shape, dtype=dtype, device=device) * (hi - lo) + lo


def fill_constant(shape, value=1.0, *, dtype=torch.float32, device=None):
    """mblas ``fill_rand_host_constant``: every element == ``value``."""
    return torch.full(shape, value, dtype=dtype, device=device)


def fill_trig(shape, scaling=1.0, *, is_sin=True, dtype=torch.float32, device=None):
    """mblas ``fill_rand_host_trig_float``: ``scaling * sin/cos(flat_index)``."""
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=dtype, device=device).reshape(shape)
    fn = torch.sin if is_sin else torch.cos
    return scaling * fn(idx)


def _is_float_token(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _parse(init):
    """Split an mblas-style init string into (name, [float params]).

    ``"norm_dist_0_1"`` -> ("norm_dist", [0.0, 1.0]); ``"uniform_-2_2"`` ->
    ("uniform", [-2.0, 2.0]); ``"trig_cos"`` -> ("trig_cos", [])."""
    toks = str(init).split("_")
    name, params = [], []
    for i, t in enumerate(toks):
        if _is_float_token(t):
            params = [float(x) for x in toks[i:]]
            break
        name.append(t)
    return "_".join(name), params


def is_constant(init):
    """True for ``"constant"`` / ``"const"`` (+ optional value suffix)."""
    return _parse(init)[0] in _CONST_NAMES


def generate(init, shape, *, dtype=torch.float32, device=None):
    """mblas ``initHost::operator()``: dispatch an init name to a distribution
    and return a high-precision tensor. ``"random"`` aliases ``norm_dist``."""
    name, p = _parse(init)
    if name in _CONST_NAMES:
        return fill_constant(shape, p[0] if p else 1.0, dtype=dtype, device=device)
    if name in _NORM_NAMES:
        mean = p[0] if len(p) > 0 else NORM_MEAN
        std = p[1] if len(p) > 1 else NORM_STD
        return fill_normal(shape, mean, std, dtype=dtype, device=device)
    if name in _UNIFORM_NAMES:
        lo = p[0] if len(p) > 0 else 0.0
        hi = p[1] if len(p) > 1 else 1.0
        return fill_uniform(shape, lo, hi, dtype=dtype, device=device)
    if name in _TRIG_NAMES:
        scaling = p[0] if p else 1.0
        return fill_trig(shape, scaling, is_sin=(name != "trig_cos"),
                         dtype=dtype, device=device)
    raise ValueError(
        f"generic_init.generate: unsupported init {init!r}; supported base "
        f"names: {sorted(_CONST_NAMES | _NORM_NAMES | _UNIFORM_NAMES | _TRIG_NAMES)}"
    )


# ===========================================================================
# Layer 2a: MX/fp4 quantizers (reuse the real aiter quantizers)
# ===========================================================================
_MXFP4_QUANT = None


def quant_mxfp4(x, *, shuffle=False):
    """High-precision tensor -> MXFP4: packed e2m1 (uint8, [*, K/2]) + per-32
    e8m0 block scale (uint8, [*, K/32]). Reuses the triton ``per_1x32`` quant
    (a real working quantizer, so the block scale is data-derived)."""
    global _MXFP4_QUANT
    if _MXFP4_QUANT is None:
        import aiter  # lazy: avoid import-time cost / cycles

        _MXFP4_QUANT = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    xq, xs = _MXFP4_QUANT(x.to(torch.bfloat16), shuffle=shuffle)
    return xq.view(torch.uint8), xs.view(torch.uint8)


def quant_mxfp8(x, block=32):
    """High-precision tensor -> MXFP8: e4m3 data + per-``block`` e8m0 scale
    (RoundUp = ceil_pow2(amax/448)). Scale is data-derived so data*scale ~= x;
    block absmax <= 448*scale guarantees the e4m3 cast never saturates."""
    rows, k = x.shape
    xb = x.float().reshape(rows, k // block, block)
    amax = xb.abs().amax(-1).clamp(min=1e-8)
    s = fp4_utils.f32_to_mx_e8m0_scale(amax, dtype=fp4_utils.MxDtypeInt.FP8_E4M3)
    sf = fp4_utils.e8m0_to_f32(s).unsqueeze(-1)
    data = (xb / sf).reshape(rows, k).to(torch.float8_e4m3fn)
    return data, s.view(torch.uint8)


def quant_nvfp4(x, block=16):
    """High-precision tensor -> NVFP4: packed e2m1 data + per-``block`` e4m3
    block scales + one fp32 per-tensor global. Two-level scaling matches the
    reference dequant ``g * (fp4 . s_e4m3)``: the global maps the tensor absmax
    onto F4_MAX*F8_MAX so every e4m3 block scale lands in [0, 448]."""
    rows, K = x.shape
    x = x.float()
    t_amax = x.abs().max().clamp(min=1e-8)
    g = (t_amax / (F4E2M1_MAX * F8E4M3_MAX)).item()  # per-tensor global (dequant mul)
    xb = x.reshape(rows, K // block, block)
    b_amax = xb.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s_e4m3 = ((b_amax / F4E2M1_MAX) / g).to(torch.float8_e4m3fn)  # per-block scale
    eff = (g * s_e4m3.float()).clamp(min=1e-8)                    # effective scale
    xq_f = (xb / eff).clamp(-F4E2M1_MAX, F4E2M1_MAX).reshape(rows, K)
    xq = fp4_utils.f32_to_mxfp4(xq_f).view(torch.uint8)
    xs = s_e4m3.reshape(rows, K // block).view(torch.uint8)
    return xq, xs, g


# ===========================================================================
# Layer 2b: neutral-constant packed fills (deterministic perf / debug)
# ===========================================================================
def _const_fp4_packed(rows, K, nibble, device):
    # Two identical e2m1 nibbles per byte, e.g. nibble 0x2 -> byte 0x22.
    byte = (int(nibble) & 0xF) * 0x11
    return torch.full((rows, K // 2), byte, dtype=torch.uint8, device=device)


def _const_u8(rows, cols, byte, device):
    return torch.full((rows, cols), int(byte), dtype=torch.uint8, device=device)


# ===========================================================================
# Layer 2c: high-level GEMM-operand builders (init -> kernel-ready tensors)
# ===========================================================================
def mxfp4_operand(rows, K, init, *, const_nibble=0x2, block=32, device=None):
    """MXFP4 operand: returns ``(packed_e2m1_u8, e8m0_scale_u8)``.

    ``constant`` -> a neutral packed byte (``const_nibble`` repeated) with a
    unit e8m0 scale; anything else -> ``generate(init) -> quant_mxfp4``."""
    if is_constant(init):
        xq = _const_fp4_packed(rows, K, const_nibble, device)
        xs = _const_u8(rows, K // block, E8M0_ONE, device)
        return xq, xs
    return quant_mxfp4(generate(init, (rows, K), device=device))


def nvfp4_operand(rows, K, init, *, const_nibble=0x2, block=16, device=None):
    """NVFP4 operand: returns ``(packed_e2m1_u8, e4m3_scale_u8, global_float)``.

    ``constant`` -> neutral packed byte + unit e4m3 block scale + unit global;
    anything else -> ``generate(init) -> quant_nvfp4`` (two-level scaling)."""
    if is_constant(init):
        xq = _const_fp4_packed(rows, K, const_nibble, device)
        xs = _const_u8(rows, K // block, E4M3_ONE, device)
        return xq, xs, 1.0
    return quant_nvfp4(generate(init, (rows, K), device=device), block)


def mxfp8_operand(rows, K, init, *, const_val=0.5, block=32, device=None):
    """MXFP8 operand: returns ``(e4m3_data, e8m0_scale_u8)``.

    ``constant`` -> every element == ``const_val`` (exact in e4m3) + unit e8m0
    scale; anything else -> ``generate(init) -> quant_mxfp8``."""
    if is_constant(init):
        data = fill_constant((rows, K), const_val, device=device).to(torch.float8_e4m3fn)
        xs = _const_u8(rows, K // block, E8M0_ONE, device)
        return data, xs
    return quant_mxfp8(generate(init, (rows, K), device=device), block)
