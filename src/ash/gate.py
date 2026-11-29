"""Novelty scores computed from snapshots, plus the decision logic.

All scores are "how much is still changing": higher = keep looping. A token halts when its score
falls below a threshold.

Snapshot scores (comparing pass p+1's snapshot units against pass p's, same layer):
* ``ternary``  signed 3-state firing (-1/0/+1 at +-alpha*rms); fraction of units newly firing or
               flipping sign. Used for signed activations (SwiGLU/GeGLU/softcapped).
* ``binary``   2-state firing (0/+1) for non-negative activations (ReLU).
* ``delta``    continuous relative change ||a' - a|| / ||a||  (mc_delta). For MoE it is computed in
               the shared residual space (output of the snapshot units), so swapped experts compare
               apples to apples.
* ``union``    like ternary/binary but against every unit that fired in passes 1..p (mc_union).
* ``router``   MoE only: total-variation shift of router scores.
MoE neuron novelty treats a newly routed expert's previous activation as 0.

Stage-0 (near free, before any attention of the next pass): ``state`` = relative change of the
core output between the last two passes, plus adapter-provided lookahead features.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from .adapters.base import SnapAct

EPS = 1e-6
SNAPSHOT_SCORES = ("ternary", "binary", "delta", "union", "router")


def fire_state(a: torch.Tensor, thr: float, signed: bool) -> torch.Tensor:
    """int8 firing state: signed -> {-1,0,+1}; non-negative -> {0,+1}."""
    af = a.float()
    pos = af > thr
    if not signed:
        return pos.to(torch.int8)
    neg = af < -thr
    return pos.to(torch.int8) - neg.to(torch.int8)


def _align_moe_prev(new: SnapAct, prev: SnapAct) -> torch.Tensor:
    """For each (token, routed slot) in ``new``, the previous activation of the *same expert*, or 0 if
    that expert was not routed on the previous pass. Returns [N, K, k]."""
    N, K, k = new.act.shape
    match = new.experts.unsqueeze(-1) == prev.experts.unsqueeze(-2)  # [N, K, Kp]
    has = match.any(-1)                                              # [N, K]
    j = match.float().argmax(-1)                                     # [N, K]
    aligned = torch.gather(prev.act, 1, j.unsqueeze(-1).expand(N, K, k))
    return torch.where(has.unsqueeze(-1), aligned, torch.zeros_like(aligned))


def snapshot_scores(new: SnapAct, prev: SnapAct, thr: float, signed: bool,
                    union_pos: Optional[torch.Tensor] = None,
                    union_neg: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Per-token scores [N] comparing a snapshot with the previous pass's snapshot of the same layer."""
    out: Dict[str, torch.Tensor] = {}
    if new.experts is not None:
        prev_a = _align_moe_prev(new, prev)
        a_new = new.act.flatten(1)
        a_old = prev_a.flatten(1)
    else:
        a_new, a_old = new.act, prev.act
    s_new = fire_state(a_new, thr, signed)
    s_old = fire_state(a_old, thr, signed)
    newly = (s_new != 0) & (s_new != s_old)
    key = "ternary" if signed else "binary"
    out[key] = newly.float().mean(-1)
    if union_pos is not None and new.experts is None:
        nu = ((s_new > 0) & ~union_pos) | ((s_new < 0) & ~union_neg)
        out["union"] = nu.float().mean(-1)
    if new.experts is not None and new.y is not None and prev.y is not None:
        yn, yo = new.y.float(), prev.y.float()
        out["delta"] = (yn - yo).norm(dim=-1) / (yo.norm(dim=-1) + EPS)
    else:
        out["delta"] = (a_new.float() - a_old.float()).norm(dim=-1) / (a_old.float().norm(dim=-1) + EPS)
    if new.router is not None and prev.router is not None:
        out["router"] = 0.5 * (new.router.float() - prev.router.float()).abs().sum(-1)
    return out


def update_union(snap: SnapAct, thr: float, signed: bool, union_pos, union_neg):
    if snap.experts is not None:
        return None, None
    s = fire_state(snap.act, thr, signed)
    up, un = s > 0, s < 0
    if union_pos is None:
        return up, un
    return union_pos | up, union_neg | un


def state_delta(h: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
    hf, pf = h.float().flatten(1), h_prev.float().flatten(1)
    return (hf - pf).norm(dim=-1) / (hf.norm(dim=-1) + EPS)


class HybridScorer:
    """Logistic combination of features -> logit of P(still thinking). Fitted once at calibration."""

    def __init__(self, features: List[str], weights: List[float], bias: float,
                 mean: List[float], std: List[float]):
        self.features, self.weights, self.bias = features, weights, bias
        self.mean, self.std = mean, std

    def __call__(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        z = None
        for f, w, m, s in zip(self.features, self.weights, self.mean, self.std):
            v = feats.get(f)
            if v is None:
                continue
            t = w * ((_feat_transform(v.float()) - m) / s)
            z = t if z is None else z + t
        if z is None:
            raise ValueError("no hybrid features available")
        return z + self.bias

    def to_dict(self):
        return dict(features=self.features, weights=self.weights, bias=self.bias, mean=self.mean, std=self.std)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _feat_transform(v: torch.Tensor) -> torch.Tensor:
    return torch.log(v.clamp_min(0) + 1e-4)
