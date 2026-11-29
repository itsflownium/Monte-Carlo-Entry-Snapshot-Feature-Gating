"""Exact importance-ordered permutation of MLP hidden units.

MLP hidden units are permutation-invariant: reordering the rows of gate/up and the matching columns
of down leaves the layer's output unchanged. We reorder once so that the snapshot units (sentinels +
random safety net) occupy the contiguous prefix ``0:k``.
"""
from __future__ import annotations

from typing import Optional

import torch


@torch.no_grad()
def permute_rows_(w: torch.Tensor, perm: torch.Tensor, dim: int = 0):
    w.copy_(w.index_select(dim, perm.to(w.device)))


@torch.no_grad()
def permute_dense_(gate: Optional[torch.Tensor], up: torch.Tensor, down: torch.Tensor, perm: torch.Tensor,
                   gate_bias=None, up_bias=None):
    """gate/up: [F, d] (rows = units), down: [d, F] (cols = units)."""
    if gate is not None:
        permute_rows_(gate, perm, 0)
    if gate_bias is not None:
        permute_rows_(gate_bias, perm, 0)
    permute_rows_(up, perm, 0)
    if up_bias is not None:
        permute_rows_(up_bias, perm, 0)
    permute_rows_(down, perm, 1)


@torch.no_grad()
def permute_fused_(gate_up: torch.Tensor, down: torch.Tensor, perm: torch.Tensor, width: int):
    """gate_up: [2F, d] = [gate; up]; down: [d, F]."""
    full = torch.cat([perm, perm + width]).to(gate_up.device)
    permute_rows_(gate_up, full, 0)
    permute_rows_(down, perm, 1)


@torch.no_grad()
def permute_moe_(gate_up: torch.Tensor, down: torch.Tensor, perms: torch.Tensor, gated: bool = True):
    """gate_up: [E, 2Fe or Fe, d]; down: [E, d, Fe]; perms: [E, Fe] (one permutation per expert)."""
    E, _, Fe = down.shape
    perms = perms.to(down.device)
    for e in range(E):
        pe = perms[e]
        rows = torch.cat([pe, pe + Fe]) if gated else pe
        gate_up[e].copy_(gate_up[e].index_select(0, rows))
        down[e].copy_(down[e].index_select(1, pe))


def round_k(width: int, frac: float, align: int) -> int:
    k = int(round(width * frac))
    k = max(align, ((k + align - 1) // align) * align)
    return min(k, width)


def build_order(leverage: torch.Tensor, k: int, sentinel_ratio: float, generator: torch.Generator) -> torch.Tensor:
    """leverage: [F] (higher = better sentinel; NaN allowed). Returns a permutation [F] whose first k
    entries are round(sentinel_ratio*k) top-leverage units followed by random units."""
    F = leverage.numel()
    lev = torch.nan_to_num(leverage.float().cpu(), nan=-1e9)
    n_sent = int(round(sentinel_ratio * k))
    order = torch.argsort(lev, descending=True)
    sent = order[:n_sent]
    rest = order[n_sent:]
    shuffled = rest[torch.randperm(rest.numel(), generator=generator)]
    rand = shuffled[: k - n_sent]
    remaining = shuffled[k - n_sent:]
    perm = torch.cat([sent, rand, remaining])
    assert perm.numel() == F and torch.unique(perm).numel() == F
    return perm
