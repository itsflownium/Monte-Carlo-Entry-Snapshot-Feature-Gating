"""Helpers shared by the real-model adapters."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def cached_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv, pos: int,
                     scale: Optional[float] = None, window: Optional[int] = None) -> torch.Tensor:
    """q: [b, Hq, S, D], k/v: [b, Hk, S, D] for positions pos..pos+S-1. kv = (PassKVCache, slot, rows).
    Writes k/v to the slot, attends over all valid cached keys (causal, optional sliding window).
    Returns [b, Hq, S, D]."""
    cache, slot, rows = kv
    S = q.shape[2]
    cache.write(slot, rows, pos, k, v)
    K, V, valid = cache.read(slot, rows, cache.end(pos, S))
    T = K.shape[2]
    dev = q.device
    qi = (pos + torch.arange(S, device=dev)).view(S, 1)
    ki = torch.arange(T, device=dev).view(1, T)
    allowed = ki <= qi
    if window is not None:
        allowed = allowed & (ki > qi - window)
    mask = (allowed.unsqueeze(0) & valid.unsqueeze(1)) | (ki == qi).unsqueeze(0)
    rep = q.shape[1] // K.shape[1]
    if rep > 1:
        K = K.repeat_interleave(rep, dim=1)
        V = V.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, K, V, attn_mask=mask.unsqueeze(1), scale=scale)


def dense_layer_cost(d: int, n_heads: int, n_kv: int, head_dim: int, ffn: int, gated: bool, ctx: int) -> dict:
    attn = 2 * d * (n_heads + 2 * n_kv) * head_dim + 2 * n_heads * head_dim * d + 4 * n_heads * head_dim * ctx
    mlp = 2 * d * ffn * (3 if gated else 2)
    return {"attn": float(attn), "mlp": float(mlp)}


def check_transformers(spec: str, family: str):
    """Raise MCFGError(TRANSFORMERS_VERSION) if the installed transformers is outside spec."""
    try:
        import transformers
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
    except Exception:  # pragma: no cover
        return
    if not SpecifierSet(spec).contains(Version(transformers.__version__)):
        from ..errors import MCFGError
        raise MCFGError("TRANSFORMERS_VERSION",
                        f"{family} needs transformers{spec}, found {transformers.__version__}",
                        f"use a separate environment with transformers{spec}")
