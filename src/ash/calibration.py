"""Offline, training-free calibration.

1. Capture: run each calibration prompt at full depth (teacher forced) and record, for every pass,
   the core output, the logits (coda applied after every pass, offline only) and full-width MLP
   activations of the snapshot layers (entry + mid).
2. Oracle labels: a decision "before pass p+1" is *still thinking* if the prediction after p passes
   is still far from the final one: KL(q_p || q_P) >= kl_thr or argmax(q_p) != argmax(q_P).
3. Leverage + permutation: score every MLP unit by how strongly its cross-pass change correlates
   with log KL(q_p || q_P); put round(sentinel_ratio*k) top units + random units first (exact
   permutation, applied to the model in place). MoE: per expert, with sentinel share shrunk for
   experts that saw fewer than ``n_min`` calibration tokens.
4. Recapture with the snapshot prefix, compute every candidate score, pick the best single snapshot
   score by AUROC, fit the hybrid logistic gate, and choose thresholds per preset by *simulating the
   exact cascade policy* (stage 0 -> entry -> mid, patience, check stride) on the calibration data:
   minimise expected FLOPs subject to the token-level false-halt rate <= 1 - recall target.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence

import torch

from .adapters.base import LoopedAdapter, SnapAct
from .config import PRESET_RECALL, GateConfig, Thresholds
from .gate import HybridScorer, _feat_transform, snapshot_scores, state_delta
from .gate import _align_moe_prev, fire_state
from .permutation import build_order, round_k
from .wrapper import Calibration

NEG, POS = float("-inf"), float("inf")


# ---------------------------------------------------------------------------- capture
@torch.no_grad()
def capture(adapter: LoopedAdapter, ids: torch.Tensor, P: int, layers: Sequence[int], kl_thr: float = 0.05):
    """ids: [1, T]. Runs all P passes (teacher forced) and returns, per pass: state vectors, snapshot
    activations of ``layers``, and oracle info vs the final pass: kl[p] = KL(q_p || q_P), still[p]."""
    B, T = ids.shape
    cache = adapter.new_cache(B, T + 1, P)
    pre = adapter.prelude(ids, 0, cache, None)
    h = None
    hs, raw = [], []
    snaps = {l: [] for l in layers}
    for p in range(P):
        x = adapter.pass_input(pre, h, p)
        for i in range(adapter.n_core):
            x, s = adapter.core_layer(i, x, p, 0, cache, None, capture=i in snaps)
            if s is not None:
                snaps[i].append(s)
        h = x
        raw.append(h)
        hs.append(adapter.state_vec(h).reshape(B * T, -1).float())
    final = torch.log_softmax(adapter.coda(raw[-1], pre, 0, cache, None).reshape(B * T, -1).float(), -1)
    fin_top = final.argmax(-1)
    kls, still = [], []
    # per-pass output statistics used by the coda-based baselines (computed after pass p+1 completes)
    base = {"b_kl_prev": [], "b_entropy": [], "b_unconf": [], "b_argmax_changed": [], "b_entropy_diff": [],
            "b_cosine": []}
    prev_lp, prev_ent = None, None
    for p in range(P):
        lp = final if p == P - 1 else torch.log_softmax(adapter.coda(raw[p], pre, 0, cache, None).reshape(B * T, -1).float(), -1)
        pr = lp.exp()
        ent = -(pr * lp).sum(-1)
        if p < P - 1:
            kl = (pr * (lp - final)).sum(-1).clamp_min(0)
            kls.append(kl)
            still.append((kl >= kl_thr) | (lp.argmax(-1) != fin_top))
        if prev_lp is not None and p < P - 1:
            base["b_kl_prev"].append((pr * (lp - prev_lp)).sum(-1).clamp_min(0))
            base["b_entropy"].append(ent)
            base["b_unconf"].append(1 - pr.max(-1).values)
            base["b_argmax_changed"].append((lp.argmax(-1) != prev_lp.argmax(-1)).float())
            base["b_entropy_diff"].append((ent - prev_ent).abs())
            a, b = hs[p], hs[p - 1]
            base["b_cosine"].append(1 - torch.nn.functional.cosine_similarity(a, b, dim=-1))
        prev_lp, prev_ent = lp, ent
    return dict(h=hs, raw=raw, snaps=snaps, kl=kls, still=still, base=base)


class _Corr:
    """Streaming Pearson correlation of many columns with one target."""

    def __init__(self, shape, device):
        z = lambda: torch.zeros(shape, dtype=torch.float64, device=device)
        self.n, self.sx, self.sxx, self.sxy = z(), z(), z(), z()
        self.sy = z(); self.syy = z()

    def add(self, X, y, index=None):
        """X: [N, F]; y: [N]; index: optional [N] group id (rows of the accumulators)."""
        X, y = X.double(), y.double()
        if index is None:
            self.n += X.shape[0]; self.sx += X.sum(0); self.sxx += (X * X).sum(0); self.sxy += (X * y[:, None]).sum(0)
            self.sy += y.sum(); self.syy += (y * y).sum()
        else:
            ones = torch.ones(X.shape[0], X.shape[1], dtype=torch.float64, device=X.device)
            self.n.index_add_(0, index, ones); self.sx.index_add_(0, index, X); self.sxx.index_add_(0, index, X * X)
            self.sxy.index_add_(0, index, X * y[:, None])
            self.sy.index_add_(0, index, y[:, None].expand_as(X).contiguous())
            self.syy.index_add_(0, index, (y * y)[:, None].expand_as(X).contiguous())

    def corr(self):
        n = self.n.clamp_min(1)
        cov = self.sxy / n - (self.sx / n) * (self.sy / n)
        vx = (self.sxx / n - (self.sx / n) ** 2).clamp_min(0)
        vy = (self.syy / n - (self.sy / n) ** 2).clamp_min(0)
        return (cov / (vx.sqrt() * vy.sqrt() + 1e-12)).float()


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    s, y = score.float().flatten(), label.bool().flatten()
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = torch.empty_like(s)
    order = s.argsort()
    r[order] = torch.arange(1, s.numel() + 1, dtype=torch.float32, device=s.device)
    # average ranks for ties
    uniq, inv, counts = torch.unique(s, return_inverse=True, return_counts=True)
    if counts.max() > 1:
        sums = torch.zeros(uniq.numel(), device=s.device).index_add_(0, inv, r)
        r = (sums / counts)[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------------------- main
class Calibrator:
    def __init__(self, adapter: LoopedAdapter, config: GateConfig, kl_thr: float = 0.05, n_min: int = 2000,
                 mid_layer: Optional[int] = None):
        self.ad = adapter
        self.cfg = config
        self.kl_thr = kl_thr
        self.n_min = n_min
        L = adapter.n_core
        self.mid = mid_layer if mid_layer is not None else (L // 2 if config.use_mid and L >= 2 else None)
        if self.mid is not None and not (0 < self.mid < L):
            self.mid = None
        self.layers = [0] + ([self.mid] if self.mid is not None else [])
        self.signed = (config.activation_kind if config.activation_kind != "auto" else adapter.activation_kind) == "signed"
        self.info: dict = {}

    # -------------------------------------------------------------- step 1-3
    @torch.no_grad()
    def select_and_permute(self, prompts: List[torch.Tensor]) -> Dict[int, torch.Tensor]:
        ad, cfg = self.ad, self.cfg
        P = cfg.max_passes
        dev = ad.device if hasattr(ad, "device") else "cuda"
        saved_k = dict(ad.snap_k)
        for l in self.layers:
            ad.snap_k[l] = ad.mlp_width[l]
        acc: Dict[int, _Corr] = {}
        sq: Dict[int, torch.Tensor] = {}      # per-unit sum of squares (dense [F]; MoE [E, F])
        cnt: Dict[int, torch.Tensor] = {}
        moe = {}
        for ids in prompts:
            cap = capture(ad, ids, P, self.layers, self.kl_thr)
            for l in self.layers:
                for p in range(1, P):
                    new, prev = cap["snaps"][l][p], cap["snaps"][l][p - 1]
                    y = torch.log(cap["kl"][p - 1] + 1e-6)
                    if new.experts is not None:
                        E = int(getattr(ad, "n_experts", 0) or getattr(getattr(ad, "cfg", None), "n_experts", 0) or 0)
                        E = max(E, int(new.experts.max()) + 1)
                        moe[l] = E
                        if l not in acc:
                            acc[l] = _Corr((E, ad.mlp_width[l]), dev)
                            sq[l] = torch.zeros(E, ad.mlp_width[l], dtype=torch.float64, device=dev)
                            cnt[l] = torch.zeros(E, dtype=torch.float64, device=dev)
                        prev_a = _align_moe_prev(new, prev)
                        d = (new.act.float() - prev_a.float()).abs()          # [N, K, F]
                        N, K, Fw = d.shape
                        ex = new.experts.reshape(-1)
                        acc[l].add(d.reshape(N * K, Fw), y.repeat_interleave(K), ex)
                        sq[l].index_add_(0, ex, new.act.float().reshape(N * K, Fw).double() ** 2)
                        cnt[l].index_add_(0, ex, torch.ones_like(ex, dtype=torch.float64))
                    else:
                        if l not in acc:
                            acc[l] = _Corr((ad.mlp_width[l],), dev)
                            sq[l] = torch.zeros(ad.mlp_width[l], dtype=torch.float64, device=dev)
                            cnt[l] = torch.zeros((), dtype=torch.float64, device=dev)
                        acc[l].add((new.act.float() - prev.act.float()).abs(), y)
                        sq[l] += new.act.float().double().pow(2).sum(0)
                        cnt[l] += new.act.shape[0]
            del cap
        for l, k in saved_k.items():
            ad.snap_k[l] = k
        gen = torch.Generator().manual_seed(cfg.seed)
        perms, self.rms = {}, {}
        for l in self.layers:
            width = ad.mlp_width[l]
            k = round_k(width, cfg.sample_frac, cfg.align)
            lev = acc[l].corr().cpu()
            if l in moe:
                E = moe[l]
                n_e = cnt[l].cpu()
                perm_e = torch.empty(E, width, dtype=torch.long)
                ss, nn_ = 0.0, 0.0
                for e in range(E):
                    ratio = cfg.sentinel_ratio * min(1.0, float(n_e[e]) / max(1, self.n_min))
                    perm_e[e] = build_order(lev[e] if n_e[e] >= 3 else torch.zeros(width), k, ratio, gen)
                    sel = perm_e[e][:k].to(sq[l].device)
                    ss += float(sq[l][e].index_select(0, sel).sum()); nn_ += float(n_e[e]) * k
                perms[l] = perm_e
                self.rms[l] = (ss / max(nn_, 1)) ** 0.5
                self.info.setdefault("expert_token_counts", {})[l] = {int(e): int(n_e[e]) for e in range(E)}
                self.info.setdefault("experts_below_n_min", {})[l] = int((n_e < self.n_min).sum())
            else:
                perms[l] = build_order(lev, k, cfg.sentinel_ratio, gen)
                sel = perms[l][:k].to(sq[l].device)
                self.rms[l] = float((sq[l].index_select(0, sel).sum() / (cnt[l] * k)).sqrt())
                self.info.setdefault("leverage_top_corr", {})[l] = float(torch.nan_to_num(lev).max())
            ad.permute_layer(l, perms[l])
            ad.snap_k[l] = k
        return perms

    # -------------------------------------------------------------- step 4
    @torch.no_grad()
    def collect(self, prompts: List[torch.Tensor]):
        """Per-decision features + labels after permutation. Returns dict of [N_tok, P-1] tensors."""
        ad, cfg = self.ad, self.cfg
        P = cfg.max_passes
        rms = self.rms
        rows = []
        self._s0_names = None
        for ids in prompts:
            cap = capture(ad, ids, P, self.layers, self.kl_thr)
            if self._s0_names is None:
                self._s0_names = list(ad.stage0_features(None, cap["raw"][1], cap["raw"][0], 2).keys()) if P >= 3 else []
            N = cap["h"][0].shape[0]
            dev0 = cap["h"][0].device
            feat = {}
            for p in range(1, P):
                f: Dict[str, torch.Tensor] = {}
                e = snapshot_scores(cap["snaps"][0][p], cap["snaps"][0][p - 1], cfg.alpha * rms[0], self.signed,
                                    *self._union(cap["snaps"][0], p, rms[0]))
                for k, v in e.items():
                    f["entry_" + k] = v
                if self.mid is not None:
                    m = snapshot_scores(cap["snaps"][self.mid][p], cap["snaps"][self.mid][p - 1],
                                        cfg.alpha * rms[self.mid], self.signed,
                                        *self._union(cap["snaps"][self.mid], p, rms[self.mid]))
                    for k, v in m.items():
                        f["mid_" + k] = v
                f["state"] = state_delta(cap["h"][p - 1], cap["h"][p - 2]) if p >= 2 else torch.full((N,), 1e3, device=dev0)
                if p >= 2:
                    for k, v in ad.stage0_features(None, cap["raw"][p - 1], cap["raw"][p - 2], p).items():
                        f["s0_" + k] = v.reshape(-1).float()
                else:
                    for k in self._s0_names:
                        f["s0_" + k] = torch.full((N,), 1e3, device=dev0)
                # coda-based baselines: decision before pass p+1 uses outputs of passes p and p-1
                for k, lst in cap["base"].items():
                    f[k] = lst[p - 2] if p >= 2 else torch.full((N,), 1e3, device=dev0)
                f["still"] = cap["still"][p - 1].float()
                f["kl"] = cap["kl"][p - 1]
                for k, v in f.items():
                    feat.setdefault(k, []).append(v)
            rows.append({k: torch.stack(v, 1) for k, v in feat.items()})
            del cap
        return {k: torch.cat([r[k] for r in rows], 0) for k in rows[0]}

    def _union(self, snaps: List[SnapAct], p: int, rms: float):
        if snaps[0].experts is not None:
            return None, None
        thr = self.cfg.alpha * rms
        up = un = None
        for q in range(p):
            s = fire_state(snaps[q].act, thr, self.signed)
            up = (s > 0) if up is None else (up | (s > 0))
            un = (s < 0) if un is None else (un | (s < 0))
        return up, un

    # -------------------------------------------------------------- fitting
    def choose_score(self, data) -> str:
        cfg = self.cfg
        y = data["still"][:, cfg.min_passes - 1:].bool()
        best, best_auc = None, -1.0
        aucs = {}
        for name in ("ternary", "binary", "union", "delta", "router"):
            key = "entry_" + name
            if key not in data:
                continue
            a = auroc(data[key][:, cfg.min_passes - 1:], y)
            aucs[name] = a
            if not math.isnan(a) and a > best_auc:
                best, best_auc = name, a
        lo0 = max(cfg.min_passes - 1, 1)
        y0 = data["still"][:, lo0:].bool()
        aucs["state"] = auroc(data["state"][:, lo0:], y0)
        self.score0, best0 = "state", (aucs["state"] if not math.isnan(aucs["state"]) else -1)
        for k in [k for k in data if k.startswith("b_")]:
            aucs[k] = auroc(data[k][:, lo0:], y0)
        for k in [k for k in data if k.startswith("s0_")]:
            a0 = auroc(data[k][:, lo0:], y0)
            aucs[k] = a0
            if not math.isnan(a0) and a0 > best0:
                self.score0, best0 = k[3:], a0
        self.info["auroc"] = aucs
        return best or "delta"

    def fit_hybrid(self, data, prefix: str, feats: List[str]) -> Optional[dict]:
        cfg = self.cfg
        cols = [f for f in feats if f in data]
        if not cols:
            return None
        lo = max(cfg.min_passes - 1, 1 if "state" in cols else 0)
        X = torch.stack([_feat_transform(data[c][:, lo:].flatten().float()) for c in cols], 1)
        y = data["still"][:, lo:].flatten().float()
        if y.sum() == 0 or y.sum() == y.numel():
            return None
        mean, std = X.mean(0), X.std(0) + 1e-6
        Z = (X - mean) / std
        w = torch.zeros(Z.shape[1], device=Z.device, requires_grad=True)
        b = torch.zeros((), device=Z.device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Z @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + 1e-3 * w.pow(2).sum()
            loss.backward()
            return loss

        with torch.enable_grad():
            opt.step(closure)
        hs = HybridScorer(cols, w.detach().cpu().tolist(), float(b.detach()), mean.cpu().tolist(), std.cpu().tolist())
        with torch.no_grad():
            sc = hs({c: data[c][:, lo:].flatten() for c in cols})
        self.info.setdefault("hybrid_auroc", {})[prefix] = auroc(sc, y.bool())
        return hs.to_dict()

    # -------------------------------------------------------------- threshold search by simulation
    def simulate(self, s0, s1, sm, still, th: torch.Tensor, P: int, costs: dict):
        """Vectorised cascade simulation.
        s0, s1, sm, still: [N, P-1] (column j = decision before pass j+2, i.e. after j+1 passes).
        th: [C, 4] candidate (tau_0, tau_low, tau_high, tau_mid).
        Returns (false_halt_rate [C], mean_cost [C], mean_passes [C])."""
        cfg = self.cfg
        C, N = th.shape[0], s1.shape[0]
        dev = s1.device
        t0, tl, thh, tm = (th[:, i].view(C, 1) for i in range(4))
        alive = torch.ones(C, N, dtype=torch.bool, device=dev)
        quiet = torch.zeros(C, N, dtype=torch.long, device=dev)
        false_halt = torch.zeros(C, N, dtype=torch.bool, device=dev)
        cost = torch.zeros(C, N, device=dev)
        passes = torch.full((C, N), float(P), device=dev)
        full, snap, mid_w = costs["layer"] * costs["L"], costs["snap"], costs["mid_waste"]
        cost += full * min(P, max(1, cfg.min_passes))  # first passes always run
        for p in range(max(1, cfg.min_passes), P):
            j = p - 1
            check = ((p - cfg.min_passes) % max(1, cfg.check_every) == 0)
            if not check:
                cost += full * alive
                continue
            st = still[:, j].bool().view(1, N)
            if cfg.use_stage0 and p >= 2:
                q0 = s0[:, j].view(1, N) < t0
            else:
                q0 = torch.zeros(1, N, dtype=torch.bool, device=dev).expand(C, N)
            q1 = s1[:, j].view(1, N) < tl
            unc = ~q0 & ~q1 & ~(s1[:, j].view(1, N) > thh)
            qm = unc & (sm[:, j].view(1, N) < tm) if sm is not None else torch.zeros_like(unc)
            q = q0 | q1 | qm
            quiet = torch.where(alive & q, quiet + 1, torch.where(alive, torch.zeros_like(quiet), quiet))
            halt = alive & q & (quiet >= max(1, cfg.patience))
            # costs of the decision
            h0 = halt & q0
            h1 = halt & ~q0 & q1
            hm = halt & ~q0 & ~q1 & qm
            cost += snap * (h1 | hm).float() + mid_w * hm.float()
            proceed = alive & ~halt
            cost += full * proceed.float()
            false_halt |= halt & st
            passes = torch.where(halt, torch.full_like(passes, float(p)), passes)
            alive = proceed
        return false_halt.float().mean(1), cost.mean(1), passes.mean(1)

    def search_thresholds(self, s0, s1, sm, still, recall: float, costs: dict):
        P = self.cfg.max_passes
        lo = max(self.cfg.min_passes - 1, 0)
        pos1 = s1[:, lo:][still[:, lo:].bool()]
        neg1 = s1[:, lo:][~still[:, lo:].bool()]
        qs_low = [0.0, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1]
        qs_high = [0.5, 0.7, 0.9, 0.97]

        def q(t, qq):
            if t.numel() == 0:
                return []
            return [float(torch.quantile(t.float(), qq))] if qq > 0 else [float(t.min()) - 1e-9]

        cand_low = [NEG] + sum((q(pos1, a) for a in qs_low), [])
        cand_high = [POS] + sum((q(neg1, a) for a in qs_high), [])
        if self.cfg.use_stage0 and s0 is not None and P > 2:
            pos0 = s0[:, max(lo, 1):][still[:, max(lo, 1):].bool()]
            cand_0 = [NEG] + sum((q(pos0, a) for a in qs_low), [])
        else:
            cand_0 = [NEG]
        if sm is not None:
            posm = sm[:, lo:][still[:, lo:].bool()]
            cand_mid = [NEG] + sum((q(posm, a) for a in qs_low), [])
        else:
            cand_mid = [NEG]
        combos = torch.tensor(list(itertools.product(cand_0, cand_low, cand_high, cand_mid)),
                              dtype=torch.float32, device=s1.device)
        combos = combos[combos[:, 2] >= combos[:, 1]]  # tau_high >= tau_low
        fh, cost, passes = [], [], []
        for chunk in combos.split(512):
            a, b, c = self.simulate(s0 if s0 is not None else torch.zeros_like(s1), s1, sm, still, chunk, P, costs)
            fh.append(a); cost.append(b); passes.append(c)
        fh, cost, passes = torch.cat(fh), torch.cat(cost), torch.cat(passes)
        ok = fh <= (1 - recall) + 1e-9
        if not bool(ok.any()):
            i = int(torch.argmin(fh))
        else:
            cc = torch.where(ok, cost, torch.full_like(cost, float("inf")))
            i = int(torch.argmin(cc))
        t = combos[i].tolist()
        return Thresholds(*t), dict(false_halt=float(fh[i]), cost_ratio=float(cost[i] / (costs["layer"] * costs["L"] * P)),
                                    avg_passes=float(passes[i]), n_candidates=int(combos.shape[0]))

    # -------------------------------------------------------------- full pipeline
    def run(self, prompts: List[torch.Tensor], ctx_len: int = 512) -> Calibration:
        ad, cfg = self.ad, self.cfg
        perms = self.select_and_permute(prompts)
        data = self.collect(prompts)
        self.data = data
        score = self.choose_score(data)
        snap_feats = [f for f in data if f.startswith("entry_")]
        hybrid = self.fit_hybrid(data, "entry", snap_feats)
        hybrid0 = self.fit_hybrid(data, "stage0", ["state"] + [k for k in data if k.startswith("s0_")])
        if hybrid0 is not None:
            hybrid0["features"] = [f[3:] if f.startswith("s0_") else f for f in hybrid0["features"]]
        lc = ad.layer_cost(ctx_len)
        layer = lc["attn"] + lc["mlp"]
        k0 = ad.snap_k[0]
        snap = lc["attn"] + lc["mlp"] * k0 / ad.mlp_width[0]
        mid_waste = 0.0
        if self.mid is not None:
            km = ad.snap_k[self.mid]
            mid_waste = (self.mid - 1) * layer + lc["mlp"] * (1 - k0 / ad.mlp_width[0]) + lc["attn"] + lc["mlp"] * km / ad.mlp_width[self.mid]
        costs = dict(layer=layer, L=ad.n_core, snap=snap, mid_waste=mid_waste)
        still = data["still"]
        thresholds, stats = {}, {}
        for mode in ("ash", "hybrid"):
            if mode == "ash":
                s1 = data["entry_" + score]
                sm = data.get("mid_" + score) if self.mid is not None else None
                s0 = data["state"] if self.score0 == "state" else data["s0_" + self.score0]
            else:
                if hybrid is None:
                    continue
                hs = HybridScorer.from_dict(hybrid)
                s1 = hs({f.replace("entry_", "entry_"): data[f] for f in hybrid["features"]})
                if self.mid is not None:
                    mf = {f: data.get(f.replace("entry_", "mid_"), data.get(f)) for f in hybrid["features"]}
                    sm = hs(mf)
                else:
                    sm = None
                s0 = (HybridScorer.from_dict(hybrid0)({f: (data["state"] if f == "state" else data["s0_" + f]) for f in hybrid0["features"]})
                      if hybrid0 else data["state"])
            for preset, rec in PRESET_RECALL.items():
                th, st = self.search_thresholds(s0, s1, sm, still, rec, costs)
                thresholds[f"{mode}:{preset}"] = th.to_dict()
                stats[f"{mode}:{preset}"] = st
        self.info["sim"] = stats
        self.info["n_tokens"] = int(still.shape[0])
        self.info["still_rate_by_pass"] = still.mean(0).tolist()
        cal = Calibration(
            rms={int(k): v for k, v in self.rms.items()},
            score=score, score0=self.score0,
            hybrid=self._rename_hybrid(hybrid), hybrid0=hybrid0,
            permutations={int(l): p.tolist() for l, p in perms.items()},
            snap_k={int(l): int(ad.snap_k[l]) for l in self.layers},
            thresholds=thresholds, mid_layer=self.mid, info=self.info,
        )
        return cal

    @staticmethod
    def _rename_hybrid(h):
        """The live gate sees un-prefixed feature names; strip the entry_ prefix."""
        if h is None:
            return None
        h = dict(h)
        h["features"] = [f.replace("entry_", "") for f in h["features"]]
        return h


def save_calibration(cal: Calibration, path: str):
    d = asdict(cal)
    with open(path, "w") as f:
        json.dump(d, f)


def upgrade_legacy_names(obj):
    """Calibrations written before the rename to ASH call the gate mode "mcfg" (mode values and
    "mcfg:<preset>" threshold keys); map them to "ash" so old files keep working."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.startswith("mcfg:"):
                k = "ash:" + k[5:]
            v = upgrade_legacy_names(v)
            if k == "mode" and v == "mcfg":
                v = "ash"
            out[k] = v
        return out
    if isinstance(obj, list):
        return [upgrade_legacy_names(v) for v in obj]
    return obj


def load_calibration(path: str) -> Calibration:
    with open(path) as f:
        d = upgrade_legacy_names(json.load(f))
    d["rms"] = {int(k): v for k, v in d["rms"].items()}
    d["permutations"] = {int(k): v for k, v in d["permutations"].items()}
    d["snap_k"] = {int(k): v for k, v in d["snap_k"].items()}
    return Calibration(**d)


def apply_calibration(adapter: LoopedAdapter, cal: Calibration):
    """Apply a saved calibration's permutations to a freshly loaded model (skipped for exports whose
    weights were already permuted before quantization)."""
    if cal.info.get("permutations_applied"):
        for l in cal.permutations:
            adapter.snap_k[int(l)] = int(cal.snap_k[int(l)])
        return
    for l, perm in cal.permutations.items():
        adapter.permute_layer(int(l), torch.tensor(perm, dtype=torch.long))
        adapter.snap_k[int(l)] = int(cal.snap_k[int(l)])
