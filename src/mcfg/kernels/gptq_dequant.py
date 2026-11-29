"""Single-pass GPTQ int4 dequantization (Triton).

Produces exactly what ``mcfg.quant.gptq.dequantize(...).to(dtype)`` produces, bit for bit:
    W[o, i] = cast_dtype(cast_fp16((code[i, o] - zero[g_idx[i], o]) * scale[g_idx[i], o]))   (fp32 math)
but in one kernel that reads the packed int4 weights once and writes W [out, in] directly, instead of
~10 int64/fp32 PyTorch ops with full-size temporaries per call. Model outputs are unchanged.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _dequant_kernel(qw_ptr, qz_ptr, sc_ptr, g_ptr, out_ptr, IN, OUT, sqw, sqz, ssc,
                        BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr):
        ib = tl.program_id(0)
        ob = tl.program_id(1)
        i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        o = ob * BLOCK_O + tl.arange(0, BLOCK_O)
        im = i < IN
        om = o < OUT
        m = im[:, None] & om[None, :]
        g = tl.load(g_ptr + i, mask=im, other=0)
        packed = tl.load(qw_ptr + (i // 8)[:, None].to(tl.int64) * sqw + o[None, :], mask=m, other=0)
        code = (packed >> ((i % 8) * 4)[:, None]) & 0xF
        zp = tl.load(qz_ptr + g[:, None].to(tl.int64) * sqz + (o // 8)[None, :], mask=m, other=0)
        zero = (zp >> ((o % 8) * 4)[None, :]) & 0xF
        s = tl.load(sc_ptr + g[:, None].to(tl.int64) * ssc + o[None, :], mask=m, other=0.0).to(tl.float32)
        w = (code.to(tl.float32) - zero.to(tl.float32)) * s
        w = w.to(tl.float16).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + o[None, :].to(tl.int64) * IN + i[:, None], w, mask=m)


def available(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda


def dequantize_fast(qweight, qzeros, scales, g_idx, dtype=torch.bfloat16, out=None) -> torch.Tensor:
    """-> W [out, in] in ``dtype``; CUDA tensors only (see ``available``)."""
    IN, OUT = qweight.shape[0] * 8, qweight.shape[1]
    if out is None:
        out = torch.empty(OUT, IN, dtype=dtype, device=qweight.device)
    BI, BO = 64, 64
    grid = (triton.cdiv(IN, BI), triton.cdiv(OUT, BO))
    _dequant_kernel[grid](qweight, qzeros, scales, g_idx, out, IN, OUT,
                          qweight.stride(0), qzeros.stride(0), scales.stride(0), BLOCK_I=BI, BLOCK_O=BO)
    return out
