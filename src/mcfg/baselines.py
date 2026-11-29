"""Baseline halting rules and the matched-recall comparison used by Checkpoint 2 / 3.

Every method is reduced to a per-decision score (higher = keep looping) and the same decision rule:
halt at the first checked pass where score < tau (with the same min_passes / patience / stride).
Thresholds are fit on *calibration* data to a target token-level false-halt rate, then evaluated on a
*disjoint held-out* set, so comparisons are out-of-sample and at matched quality.

Baselines (cost per check in parentheses):
* ``state``            ||h_p - h_{p-1}|| / ||h_p||                       (free)
* ``b_cosine``         1 - cos(h_p, h_{p-1})  (Huginn "cosine")           (free)
* ``s0_ouro_exit``     1 - sigmoid(Ouro's trained exit gate)              (one dot product)
* ``s0_msg``           TML message-lookahead change                       (small)
* ``b_kl_prev``        KL(q_p || q_{p-1})  (Huginn "kl")                  (coda + LM head every pass)
* ``b_entropy``        entropy of q_p                                     (coda + LM head)
* ``b_entropy_diff``   |H_p - H_{p-1}|  (Huginn "entropy-diff")           (coda + LM head)
* ``b_unconf``         1 - max prob (coda confidence)                     (coda + LM head)
* ``b_argmax_changed`` argmax changed since last pass (Huginn "argmax-stability", 1-step) (coda + LM head)
MCFG methods use their calibrated cascade (stage 0 -> entry -> mid) through Calibrator.simulate.
"""
from __future__ import annotations

from typing import Dict, List

import torch

CODA_BASED = {"b_kl_prev", "b_entropy", "b_entropy_diff", "b_unconf", "b_argmax_changed"}
FREE = {"state", "b_cosine", "s0_ouro_exit", "s0_msg"}


def simulate_single(score: torch.Tensor, still: torch.Tensor, tau: torch.Tensor, P: int, min_passes: int,
                    full: float, check_cost: float, patience: int = 1, check_every: int = 1, first_valid: int = 1):
    """score, still: [N, P-1] (column p-1 = decision after p passes). tau: [C].
    Returns (false_halt_rate [C], cost_ratio [C], avg_passes [C])."""
    C, N = tau.numel(), score.shape[0]
    dev = score.device
    tau = tau.view(C, 1)
    alive = torch.ones(C, N, dtype=torch.bool, device=dev)
    quiet = torch.zeros(C, N, dtype=torch.long, device=dev)
    fh = torch.zeros(C, N, dtype=torch.bool, device=dev)
    passes = torch.full((C, N), float(P), device=dev)
    cost = torch.full((C, N), full * min(P, max(1, min_passes)), device=dev)
    for p in range(max(1, min_passes), P):
        if (p - min_passes) % max(1, check_every) != 0 or p < first_valid:
            cost += full * alive
            continue
        q = score[:, p - 1].view(1, N) < tau
        quiet = torch.where(alive & q, quiet + 1, torch.where(alive, torch.zeros_like(quiet), quiet))
        halt = alive & q & (quiet >= patience)
        cost += check_cost * alive.float()          # the score itself is paid for every alive token
        fh |= halt & still[:, p - 1].bool().view(1, N)
        passes = torch.where(halt, torch.full_like(passes, float(p)), passes)
        alive = alive & ~halt
        cost += full * alive.float()
    return fh.float().mean(1), cost.mean(1) / (full * P), passes.mean(1)


def fit_single(score_cal, still_cal, P, cfg, full, check_cost, target_fh, first_valid=1):
    """Largest tau (most halting) whose calibration false-halt rate <= target."""
    lo = max(cfg.min_passes - 1, first_valid - 1)
    pos = score_cal[:, lo:][still_cal[:, lo:].bool()]
    qs = torch.linspace(0, 0.3, 61, device=score_cal.device)
    cands = torch.cat([torch.tensor([float("-inf")], device=score_cal.device),
                       torch.quantile(pos.float(), qs) if pos.numel() else torch.zeros(0, device=score_cal.device)])
    fh, cost, _ = simulate_single(score_cal, still_cal, cands, P, cfg.min_passes, full, check_cost,
                                  cfg.patience, cfg.check_every, first_valid)
    ok = fh <= target_fh + 1e-9
    i = int(torch.argmin(torch.where(ok, cost, torch.full_like(cost, float("inf")))))
    return float(cands[i])


def compare(data_cal: Dict[str, torch.Tensor], data_eval: Dict[str, torch.Tensor], cfg, costs: dict,
            coda_cost: float, recall_targets: Dict[str, float], methods: List[str]) -> dict:
    """Out-of-sample matched-recall comparison of single-score methods."""
    from .calibration import auroc
    P = cfg.max_passes
    full = costs["layer"] * costs["L"]
    out = {}
    lo = max(cfg.min_passes - 1, 0)
    for m in methods:
        if m not in data_cal or m not in data_eval:
            continue
        first_valid = 2 if (m == "state" or m.startswith("b_") or m.startswith("s0_")) else 1
        cc = coda_cost if m in CODA_BASED else 0.0
        lo_m = max(lo, first_valid - 1)
        res = {"auroc_eval": auroc(data_eval[m][:, lo_m:], data_eval["still"][:, lo_m:].bool()),
               "check_cost_frac_of_pass": cc / full}
        for preset, rec in recall_targets.items():
            tau = fit_single(data_cal[m], data_cal["still"], P, cfg, full, cc, 1 - rec, first_valid)
            fh, cost, ps = simulate_single(data_eval[m], data_eval["still"], torch.tensor([tau], device=data_eval[m].device),
                                           P, cfg.min_passes, full, cc, cfg.patience, cfg.check_every, first_valid)
            res[preset] = {"tau": tau, "false_halt": float(fh[0]), "cost_ratio": float(cost[0]), "avg_passes": float(ps[0])}
        out[m] = res
    return out
