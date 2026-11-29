"""Expert-indexed GEMV for decode-time MoE (Triton): CUDA-graph safe, no host sync, no weight copies.

    out[m, n] = sum_{k < K} x[m, k] * W[e[m], row_lo + n, col_lo + k]      (fp32 accumulate)

Used for both projections of a routed (token, expert) pair:
* gate/up:  W = gate_up [E, 2F, d], rows = unit range, cols = all of d
* down:     W = down    [E, d, F],  rows = all of d,    cols = unit range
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
    def _gemv_kernel(x_ptr, w_ptr, e_ptr, out_ptr, N, K, row_lo, col_lo,
                     sxm, swe, swr, sxo, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        m = tl.program_id(0)
        nb = tl.program_id(1)
        e = tl.load(e_ptr + m).to(tl.int64)
        rows = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        wbase = w_ptr + e * swe + (row_lo + rows)[:, None].to(tl.int64) * swr
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            kmask = ks < K
            xv = tl.load(x_ptr + m * sxm + ks, mask=kmask, other=0.0).to(tl.float32)
            wv = tl.load(wbase + (col_lo + ks)[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        tl.store(out_ptr + m * sxo + rows, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def expert_gemv(x: torch.Tensor, W: torch.Tensor, e: torch.Tensor, row_lo: int, n_rows: int,
                col_lo: int = 0, n_cols: int = None) -> torch.Tensor:
    """x: [M, K] (rows already gathered per pair), W: [E, R, C] with unit stride on the last dim,
    e: [M] expert id per row. Returns [M, n_rows] in x.dtype."""
    M = x.shape[0]
    K = x.shape[1] if n_cols is None else n_cols
    if not (_HAS_TRITON and x.is_cuda):
        Wsel = W[e.long(), row_lo:row_lo + n_rows, col_lo:col_lo + K]          # reference / CPU path
        return torch.einsum("mk,mnk->mn", x.float(), Wsel.float()).to(x.dtype)
    assert W.stride(2) == 1
    x = x.contiguous()
    out = torch.empty(M, n_rows, dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    BLOCK_N, BLOCK_K = 32, 128
    grid = (M, triton.cdiv(n_rows, BLOCK_N))
    _gemv_kernel[grid](x, W, e.to(torch.int32).contiguous(), out, n_rows, K, row_lo, col_lo,
                       x.stride(0), W.stride(0), W.stride(1), out.stride(0), BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return out
