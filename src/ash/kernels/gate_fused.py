"""Fused gate scoring kernel (Triton).

One launch computes, per token row, from the snapshot activations of pass p+1 (``a_new``) and of
pass p (``a_old``):
  * ternary/binary novelty  = fraction of units newly firing (or flipping sign) at +-thr
  * mc_delta                = ||a_new - a_old|| / (||a_old|| + eps)
and the halt decision ``score < tau`` for the selected score. Replaces ~8 separate PyTorch kernels.
Falls back to the PyTorch reference when Triton/CUDA is unavailable.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

EPS = 1e-6

if _HAS_TRITON:

    @triton.jit
    def _gate_kernel(a_new_ptr, a_old_ptr, nov_ptr, delta_ptr, halt_ptr, K, stride_n, stride_o,
                     thr, tau, use_delta: tl.constexpr, signed: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        newly = tl.zeros([BLOCK], dtype=tl.float32)
        dsq = tl.zeros([BLOCK], dtype=tl.float32)
        osq = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, K, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < K
            an = tl.load(a_new_ptr + row * stride_n + offs, mask=m, other=0.0).to(tl.float32)
            ao = tl.load(a_old_ptr + row * stride_o + offs, mask=m, other=0.0).to(tl.float32)
            sn = (an > thr).to(tl.int32)
            so = (ao > thr).to(tl.int32)
            if signed:
                sn = sn - (an < -thr).to(tl.int32)
                so = so - (ao < -thr).to(tl.int32)
            nw = ((sn != 0) & (sn != so)) & m
            newly += nw.to(tl.float32)
            d = an - ao
            dsq += d * d
            osq += ao * ao
        nov = tl.sum(newly, 0) / K
        delta = tl.sqrt(tl.sum(dsq, 0)) / (tl.sqrt(tl.sum(osq, 0)) + 1e-6)
        tl.store(nov_ptr + row, nov)
        tl.store(delta_ptr + row, delta)
        score = delta if use_delta else nov
        tl.store(halt_ptr + row, (score < tau).to(tl.int8))


def gate_scores_reference(a_new, a_old, thr, tau, use_delta, signed):
    an, ao = a_new.float(), a_old.float()
    sn = (an > thr).int()
    so = (ao > thr).int()
    if signed:
        sn = sn - (an < -thr).int()
        so = so - (ao < -thr).int()
    nov = ((sn != 0) & (sn != so)).float().mean(-1)
    delta = (an - ao).norm(dim=-1) / (ao.norm(dim=-1) + EPS)
    score = delta if use_delta else nov
    return nov, delta, score < tau


def gate_scores(a_new: torch.Tensor, a_old: torch.Tensor, thr: float, tau: float, use_delta: bool, signed: bool):
    """a_new, a_old: [N, K] (any float dtype, row-contiguous). Returns (novelty, delta, halt_mask)."""
    if not (_HAS_TRITON and a_new.is_cuda) or a_new.shape[0] == 0:
        return gate_scores_reference(a_new, a_old, thr, tau, use_delta, signed)
    a_new = a_new.contiguous()
    a_old = a_old.contiguous()
    N, K = a_new.shape
    nov = torch.empty(N, dtype=torch.float32, device=a_new.device)
    delta = torch.empty_like(nov)
    halt = torch.empty(N, dtype=torch.int8, device=a_new.device)
    BLOCK = min(1024, triton.next_power_of_2(K))
    tau_f = float(tau) if tau != float("inf") else 3.0e38
    tau_f = tau_f if tau != float("-inf") else -3.0e38
    _gate_kernel[(N,)](a_new, a_old, nov, delta, halt, K, a_new.stride(0), a_old.stride(0),
                       float(thr), tau_f, use_delta=bool(use_delta), signed=bool(signed), BLOCK=BLOCK)
    return nov, delta, halt.bool()
