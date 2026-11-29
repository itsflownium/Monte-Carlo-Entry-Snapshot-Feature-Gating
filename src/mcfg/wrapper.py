"""MCFGGenerator: the gated decode loop.

Prefill always runs at full depth (``max_passes``) so every per-pass cache slot exists for prompt
tokens. Each decode step then runs the prelude once and loops the core; before pass p (p >=
min_passes) a token can halt at

  stage 0  near-free signals (no attention, no snapshot)       -> score_0 < tau_0
  entry    snapshot of core layer 0 (attention + units 0:k)    -> score   < tau_low
  mid      snapshot of core layer L//2 (uncertain tokens only) -> score   < tau_mid

Tokens with entry score > tau_high, or that survive the mid check, finish the pass while reusing all
snapshot work. A halted token's per-pass cache slots for the remaining passes are filled with its
last completed pass (``kv_policy="fill"``) or masked (``"mask"``); any half-written snapshot entry
is overwritten either way. Finally the coda runs once on each token's last state.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .adapters.base import LoopedAdapter, SnapAct
from .config import GateConfig
from .gate import HybridScorer, SNAPSHOT_SCORES, snapshot_scores, state_delta, update_union

STAGES = ("stage0", "entry", "mid", "max", "fixed")


@dataclass
class Calibration:
    """Per-model calibration data produced by mcfg.calibration (loaded from JSON)."""

    rms: Dict[int, float] = field(default_factory=dict)          # core layer -> activation RMS
    score: str = "ternary"                                        # snapshot score used by mode=mcfg
    score0: str = "state"                                         # stage-0 score
    hybrid: Optional[dict] = None                                 # HybridScorer dict for snapshot stage
    hybrid0: Optional[dict] = None                                # HybridScorer dict for stage 0
    permutations: Dict[int, list] = field(default_factory=dict)  # core layer -> unit order
    snap_k: Dict[int, int] = field(default_factory=dict)
    thresholds: Dict[str, dict] = field(default_factory=dict)    # preset -> Thresholds dict
    mid_layer: Optional[int] = None
    info: dict = field(default_factory=dict)


@dataclass
class Telemetry:
    passes: List[List[int]] = field(default_factory=list)      # [step][row]
    stage: List[List[str]] = field(default_factory=list)
    flops: List[List[float]] = field(default_factory=list)
    full_flops: List[float] = field(default_factory=list)      # per step, cost of fixed max depth per token
    host_syncs: int = 0
    prefill_passes: Optional[List[List[int]]] = None   # per prompt token (gate_prefill=True only)
    wall_s: float = 0.0
    prefill_s: float = 0.0

    def summary(self) -> dict:
        if not self.passes:
            return {}
        P = torch.tensor(self.passes, dtype=torch.float32)
        Fl = torch.tensor(self.flops, dtype=torch.float32)
        full = torch.tensor(self.full_flops, dtype=torch.float32).unsqueeze(1)
        stages: Dict[str, int] = {}
        for row in self.stage:
            for s in row:
                stages[s] = stages.get(s, 0) + 1
        n = P.numel()
        return {
            "tokens": n,
            "avg_passes": P.mean().item(),
            "flops_ratio_vs_max_depth": (Fl.sum() / (full * torch.ones_like(Fl)).sum()).item(),
            "halt_stage_counts": stages,
            "host_syncs_per_step": self.host_syncs / max(1, len(self.passes)),
            "decode_ms_per_step": 1000 * self.wall_s / max(1, len(self.passes)),
            "prefill_s": self.prefill_s,
        }


@dataclass
class GenerateOutput:
    sequences: torch.Tensor
    telemetry: Telemetry
    logits: Optional[List[torch.Tensor]] = None


class MCFGGenerator:
    def __init__(self, adapter: LoopedAdapter, config: Optional[GateConfig] = None,
                 calibration: Optional[Calibration] = None):
        self.adapter = adapter
        self.config = config or GateConfig()
        self.calib = calibration or Calibration()
        self.use_kernel = True
        self._hybrid = HybridScorer.from_dict(self.calib.hybrid) if self.calib.hybrid else None
        self._hybrid0 = HybridScorer.from_dict(self.calib.hybrid0) if self.calib.hybrid0 else None
        if self.calib.snap_k:
            for i, k in self.calib.snap_k.items():
                adapter.snap_k[int(i)] = int(k)
        # thresholds: explicit config values win; otherwise take the calibrated ones for mode:preset
        from .config import Thresholds
        if self.config.thresholds == Thresholds() and self.config.mode in ("mcfg", "hybrid", "stage0"):
            key = f"{'mcfg' if self.config.mode == 'stage0' else self.config.mode}:{self.config.preset}"
            if key in self.calib.thresholds:
                self.config.thresholds = Thresholds(**self.calib.thresholds[key])

    # ------------------------------------------------------------------ helpers
    @property
    def signed(self) -> bool:
        ak = self.config.activation_kind
        if ak == "auto":
            ak = self.adapter.activation_kind
        return ak == "signed"

    def _thr(self, layer: int) -> float:
        rms = self.calib.rms.get(layer, self.calib.rms.get(str(layer), None))
        return self.config.alpha * (rms if rms is not None else 1.0)

    def mid_layer(self) -> Optional[int]:
        L = self.adapter.n_core
        if not self.config.use_mid or L < 2:
            return None
        m = self.calib.mid_layer if self.calib.mid_layer is not None else L // 2
        return m if 0 < m < L else None

    def _score(self, feats: Dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        mode = self.config.mode
        if stage == "stage0":
            if mode == "hybrid" and self._hybrid0 is not None:
                return self._hybrid0(feats)
            return feats[self.calib.score0]
        if mode == "hybrid" and self._hybrid is not None:
            return self._hybrid(feats)
        name = self.calib.score if self.config.score == "auto" else self.config.score
        if name == "ternary" and not self.signed:
            name = "binary"
        if name == "binary" and self.signed:
            name = "ternary"
        if name not in feats:
            name = "delta"
        return feats[name]

    def _layer_costs(self, ctx_len: int):
        lc = self.adapter.layer_cost(ctx_len)
        return lc["attn"], lc["mlp"]

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32,
                 attention_mask: Optional[torch.Tensor] = None, eos_token_id: Optional[int] = None,
                 temperature: float = 0.0, top_p: float = 1.0, return_logits: bool = False,
                 sync_cuda: bool = True, stream_callback=None) -> GenerateOutput:
        dev = input_ids.device
        B, T0 = input_ids.shape
        base_ad = self.adapter
        self._use_graph_adapter(B, dev, attention_mask)
        try:
            return self._generate(input_ids, max_new_tokens, attention_mask, eos_token_id, temperature, top_p,
                                  return_logits, sync_cuda, stream_callback)
        finally:
            self.adapter = base_ad

    def _use_graph_adapter(self, B, dev, attention_mask=None) -> bool:
        """Swap in the CUDA-graph proxy when this call can use it (batch 1, CUDA, dense KV, no padding)."""
        base_ad = self.adapter
        ok = (self.config.cuda_graphs and B == 1 and dev.type == "cuda" and self.config.kv_storage == "dense"
              and getattr(base_ad, "graph_safe", False) and attention_mask is None)
        if ok:
            if getattr(self, "_graphed", None) is None:
                from .graphs import GraphedAdapter
                self._graphed = GraphedAdapter(base_ad)
            self.adapter = self._graphed
        return ok

    def _generate(self, input_ids, max_new_tokens, attention_mask, eos_token_id, temperature, top_p,
                  return_logits, sync_cuda, stream_callback):
        cfg, ad = self.config, self.adapter
        dev = input_ids.device
        B, T0 = input_ids.shape
        P = cfg.max_passes
        max_len = T0 + max_new_tokens + 1
        from .kv_carry import kv_storage
        with kv_storage(cfg.kv_storage):
            cache = ad.new_cache(B, max_len, P)
        self.last_cache = cache
        tel = Telemetry()
        gen_logits = [] if return_logits else None
        g = torch.Generator(device=dev).manual_seed(cfg.seed) if temperature > 0 else None

        # ---------------- prefill (fixed full depth unless gate_prefill)
        t0 = time.perf_counter()
        if attention_mask is not None:
            cache.set_padding(attention_mask)
        # gate_prefill=False (default): the prompt runs at full depth in parallel. True (ablation): the first
        # token runs at full depth and the rest of the prompt goes through the gated decode loop.
        n_full = 1 if (cfg.gate_prefill and cfg.mode != "off") else T0
        pre = ad.prelude(input_ids[:, :n_full], 0, cache, None)
        h = None
        for p in range(P):
            x = ad.pass_input(pre, h, p)
            for i in range(ad.n_core):
                x, _ = ad.core_layer(i, x, p, 0, cache, None)
            h = x
        logits = ad.coda(h, pre, 0, cache, None)[:, -1]
        if n_full < T0:
            rd = torch.full((B,), P, dtype=torch.long, device=dev)
            ptel = Telemetry()
            for t in range(n_full, T0):
                logits, rd = self._decode_step(input_ids[:, t:t + 1], t, cache, ptel, True, rd)
            tel.prefill_passes = ptel.passes
        if sync_cuda and dev.type == "cuda":
            torch.cuda.synchronize()
        tel.prefill_s = time.perf_counter() - t0

        seqs = input_ids
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        row_depth = torch.full((B,), P, dtype=torch.long, device=dev)
        t_dec = time.perf_counter()
        for step in range(max_new_tokens):
            nxt = self._sample(logits, temperature, top_p, g)
            if eos_token_id is not None:
                nxt = torch.where(finished, torch.full_like(nxt, eos_token_id), nxt)
            seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)
            if return_logits:
                gen_logits.append(logits.float().cpu())
            if stream_callback is not None:
                stream_callback(nxt)
            if eos_token_id is not None:
                finished |= nxt == eos_token_id
                if bool(finished.all()):
                    break
            if step == max_new_tokens - 1:
                break
            pos = T0 + step
            decide_step = (cfg.chunk <= 1) or (step % cfg.chunk == 0)
            logits, row_depth = self._decode_step(nxt.unsqueeze(1), pos, cache, tel, decide_step, row_depth)
        if sync_cuda and dev.type == "cuda":
            torch.cuda.synchronize()
        tel.wall_s = time.perf_counter() - t_dec
        return GenerateOutput(seqs, tel, gen_logits)

    @staticmethod
    def _sample(logits, temperature, top_p, g):
        if temperature <= 0:
            return logits.argmax(-1)
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = probs.sort(-1, descending=True)
            keep = sp.cumsum(-1) - sp < top_p
            sp = sp * keep
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        return torch.multinomial(probs, 1, generator=g).squeeze(-1)

    # ------------------------------------------------------------------ one decode step
    def _decode_step(self, ids, pos, cache, tel: Telemetry, decide_step: bool, row_depth: torch.Tensor):
        cfg, ad = self.config, self.adapter
        dev = ids.device
        B = ids.shape[0]
        P, L = cfg.max_passes, ad.n_core
        mid = self.mid_layer()
        gating = cfg.mode != "off" and (decide_step or cfg.chunk <= 1)
        fixed_depth = (cfg.mode != "off") and not gating  # chunk mode, non-decision step
        attn_c, mlp_c = self._layer_costs(pos + 1)
        layer_c = attn_c + mlp_c

        pre_all = ad.prelude(ids, pos, cache, None)
        out_h = None
        passes_done = torch.zeros(B, dtype=torch.long, device=dev)
        stage_of = ["max"] * B
        flops = torch.zeros(B, dtype=torch.float64)
        quiet = torch.zeros(B, dtype=torch.long, device=dev)

        active = torch.arange(B, device=dev)
        all_rows = True
        h: Optional[torch.Tensor] = None
        h_prev: Optional[torch.Tensor] = None
        prev_snap: Dict[int, SnapAct] = {}
        union = {}  # layer -> (pos, neg)
        conv_pre = cache.conv_snapshot([ad.core_slot(p, i) for p in range(P) for i in range(L)]) if cache.conv else None
        conv_slots = [ad.core_slot(p, i) for p in range(P) for i in range(L)]
        # snapshot units are only needed when the gate will compare passes
        capture_layers = ({0} | ({mid} if mid is not None else set())) if gating else set()

        def rows_arg():
            return None if all_rows else active

        def finalize(local_mask: torch.Tensor, p_done: int, stage: str, extra_flops: torch.Tensor = None):
            """Halt the active rows selected by local_mask after completing p_done passes."""
            nonlocal active, all_rows, h, h_prev, prev_snap, union
            if not bool(local_mask.any()):
                return local_mask
            loc = local_mask.nonzero(as_tuple=True)[0]
            glob = active.index_select(0, loc)
            nonlocal out_h
            if out_h is None:
                out_h = torch.empty((B,) + tuple(h.shape[1:]), dtype=h.dtype, device=dev)
            out_h[glob] = h.index_select(0, loc)
            passes_done[glob] = p_done
            for gi in glob.tolist():
                stage_of[gi] = stage
            if extra_flops is not None:
                flops[glob.cpu()] += extra_flops.index_select(0, loc.cpu()).double()
            # fill / mask the remaining passes' cache slots (also overwrites half-written snapshot slots)
            if p_done < P:
                src = [ad.core_slot(p_done - 1, i) for i in range(L)]
                dst = [[ad.core_slot(q, i) for q in range(p_done, P)] for i in range(L)]
                cache.carry_forward(src, dst, glob, pos, cfg.kv_policy)
                if conv_pre is not None:
                    if cfg.kv_policy == "fill":
                        cache.conv_carry_forward(conv_pre, conv_slots, src, dst, glob)
                    else:
                        cache.conv_restore(conv_pre, conv_slots, [s for d in dst for s in d], glob)
            keep = ~local_mask
            kidx = keep.nonzero(as_tuple=True)[0]
            active = active.index_select(0, kidx)
            all_rows = all_rows and bool(keep.all())
            h = h.index_select(0, kidx)
            if h_prev is not None:
                h_prev = h_prev.index_select(0, kidx)
            prev_snap = {l: s.select(kidx) for l, s in prev_snap.items()}
            union = {l: (u[0].index_select(0, kidx), u[1].index_select(0, kidx)) for l, u in union.items() if u[0] is not None}
            return keep

        for p in range(P):
            if active.numel() == 0:
                break
            pre = pre_all if all_rows else ad.select_pre(pre_all, active)
            # chunk mode, non-decision step: stop rows that reached their decided depth
            if fixed_depth and p > 0:
                stop = row_depth.index_select(0, active) <= p
                tel.host_syncs += 1
                if bool(stop.any()):
                    finalize(stop, p, "fixed")
                    if active.numel() == 0:
                        break
                    pre = pre_all if all_rows else ad.select_pre(pre_all, active)
            x = ad.pass_input(pre, h, p)
            check = (gating and p >= cfg.min_passes and p > 0 and
                     ((p - cfg.min_passes) % max(1, cfg.check_every) == 0))
            n_act = active.numel()
            pass_flops = torch.full((n_act,), float(L * layer_c), dtype=torch.float64)
            if not check:
                x, snaps = ad.core_range(0, L, x, p, pos, cache, rows_arg(), tuple(sorted(capture_layers)))
                for i, s_ in snaps.items():
                    prev_snap[i] = s_
                    self._upd_union(union, i, s_)
                flops[active.cpu()] += pass_flops
                h_prev, h = h, x
                continue

            th = cfg.thresholds
            if cfg.mode == "random":  # Checkpoint 1: content-independent halting to test KV carry-forward
                if p == cfg.random_halt_pass:
                    g_ = torch.Generator(device="cpu").manual_seed(cfg.seed * 1_000_003 + pos)
                    r_ = torch.rand(B, generator=g_).to(dev).index_select(0, active)
                    halt_r = r_ < cfg.random_halt_prob
                    tel.host_syncs += 1
                    if bool(halt_r.any()):
                        finalize(halt_r, p, "random")
                        if active.numel() == 0:
                            break
                        pre = pre_all if all_rows else ad.select_pre(pre_all, active)
                        x = ad.pass_input(pre, h, p)
                x, snaps = ad.core_range(0, L, x, p, pos, cache, rows_arg(), ())
                flops[active.cpu()] += float(L * layer_c)
                h_prev, h = h, x
                continue
            # ---------------- stage 0 (near-free)
            if cfg.use_stage0 and h_prev is not None:
                def _s0(pre_, h_, hp_, _p=p):
                    f = {"state": state_delta(ad.state_vec(h_), ad.state_vec(hp_))}
                    f.update(ad.stage0_features(pre_, h_, hp_, _p))
                    return self._score(f, "stage0")
                s0 = self._graphed_fn(ad, ("stage0", p), _s0, (pre, h, h_prev), pos)
                quiet0 = s0 < th.tau_0
                halt0 = self._patience(quiet, active, quiet0)
                tel.host_syncs += 1
                if bool(halt0.any()):
                    finalize(halt0, p, "stage0")
                    if active.numel() == 0:
                        break
                    pre = pre_all if all_rows else ad.select_pre(pre_all, active)
                    x = ad.pass_input(pre, h, p)
                    n_act = active.numel()

            if cfg.mode == "stage0":  # stage-0-only gating: no snapshots, finish the pass normally
                x, snaps = ad.core_range(0, L, x, p, pos, cache, rows_arg(), tuple(sorted(capture_layers)))
                prev_snap.update(snaps)
                flops[active.cpu()] += float(L * layer_c)
                h_prev, h = h, x
                continue

            # ---------------- entry snapshot (layer 0)
            k0 = ad.snap_k[0]
            snap_cost = attn_c + mlp_c * k0 / max(1, ad.mlp_width[0])
            if ad.split_mlp:
                snap = ad.core_layer_snapshot(0, x, p, pos, cache, rows_arg())
                cur0 = snap.snap
            else:
                x0_full, cur0 = ad.core_layer(0, x, p, pos, cache, rows_arg(), capture=True)
                snap_cost = layer_c
            sc = self._graphed_fn(ad, ("entry", p), self._score_fn(0, "entry", union),
                                  (cur0, prev_snap[0], *union.get(0, (None, None)), ad.state_vec(h),
                                   None if h_prev is None else ad.state_vec(h_prev)), pos)
            quiet1 = sc < th.tau_low
            halt1 = self._patience(quiet, active, quiet1)
            proceed_direct = sc > th.tau_high
            tel.host_syncs += 1
            any_halt1, any_unc = torch.stack([halt1.any(), (~proceed_direct).any()]).tolist()
            if any_halt1:
                ef = torch.full((active.numel(),), snap_cost, dtype=torch.float64)
                keep = finalize(halt1, p, "entry", ef)
                if active.numel() == 0:
                    break
                kidx = keep.nonzero(as_tuple=True)[0]
                cur0 = cur0.select(kidx)
                proceed_direct = proceed_direct.index_select(0, kidx)
                if ad.split_mlp:
                    snap.snap = cur0
                    snap.resume = self._select_resume(snap.resume, keep)
                    snap.resume["_rows"] = rows_arg()  # surviving rows (adapters whose finish touches the cache)
                else:
                    x0_full = x0_full.index_select(0, kidx)
            x = ad.core_layer_finish(snap) if ad.split_mlp else x0_full
            prev_snap[0] = cur0
            self._upd_union(union, 0, cur0)
            pf = torch.full((active.numel(),), float(L * layer_c), dtype=torch.float64)

            # ---------------- layers 1..L-1, with mid-core check for uncertain tokens
            uncertain = ~proceed_direct
            unc_any = any_unc if not any_halt1 else bool(uncertain.any())
            seg_end = mid if (mid is not None and unc_any) else L
            if seg_end > 1:
                x, snaps = ad.core_range(1, seg_end, x, p, pos, cache, rows_arg(),
                                         tuple(i for i in sorted(capture_layers) if 1 <= i < seg_end))
                for i, s_ in snaps.items():
                    prev_snap[i] = s_
                    self._upd_union(union, i, s_)
            for i in ([mid] if seg_end != L else []):
                if True:
                    km = ad.snap_k[mid]
                    snap_m = ad.core_layer_snapshot(mid, x, p, pos, cache, rows_arg()) if ad.split_mlp else None
                    if snap_m is not None:
                        curm = snap_m.snap
                    else:
                        xm_full, curm = ad.core_layer(mid, x, p, pos, cache, rows_arg(), capture=True)
                    scm = self._graphed_fn(ad, ("mid", p), self._score_fn(mid, "mid", union),
                                           (curm, prev_snap[mid], *union.get(mid, (None, None)), ad.state_vec(h),
                                            None if h_prev is None else ad.state_vec(h_prev)), pos)
                    halt_m = uncertain & (scm < th.tau_mid)
                    tel.host_syncs += 1
                    if bool(halt_m.any()):
                        wasted = mid * layer_c + attn_c + mlp_c * km / max(1, ad.mlp_width[mid]) + (snap_cost - attn_c - mlp_c * k0 / max(1, ad.mlp_width[0]))
                        ef = torch.full((active.numel(),), wasted, dtype=torch.float64)
                        keep = finalize(halt_m, p, "mid", ef)
                        if active.numel() == 0:
                            break
                        kidx = keep.nonzero(as_tuple=True)[0]
                        x = x.index_select(0, kidx)
                        uncertain = uncertain.index_select(0, kidx)
                        curm = curm.select(kidx)
                        if snap_m is not None:
                            snap_m.snap = curm
                            snap_m.resume = self._select_resume(snap_m.resume, keep)
                            snap_m.resume["_rows"] = rows_arg()
                        else:
                            xm_full = xm_full.index_select(0, kidx)
                    x = ad.core_layer_finish(snap_m) if snap_m is not None else xm_full
                    prev_snap[mid] = curm
                    self._upd_union(union, mid, curm)
                    if mid + 1 < L:
                        x, snaps = ad.core_range(mid + 1, L, x, p, pos, cache, rows_arg(),
                                                 tuple(i for i in sorted(capture_layers) if i > mid))
                        for i2, s_ in snaps.items():
                            prev_snap[i2] = s_
                            self._upd_union(union, i2, s_)
            if active.numel() == 0:
                break
            flops[active.cpu()] += float(L * layer_c)
            h_prev, h = h, x

        if active.numel() > 0:
            if out_h is None:
                out_h = torch.empty((B,) + tuple(h.shape[1:]), dtype=h.dtype, device=dev)
            out_h[active] = h
            passes_done[active] = P if not fixed_depth else torch.minimum(row_depth.index_select(0, active), torch.tensor(P, device=dev))
        logits = ad.coda(out_h, pre_all, pos, cache, None)[:, -1]
        pd = passes_done.tolist()
        tel.passes.append(pd)
        tel.stage.append(stage_of if cfg.mode != "off" else ["fixed"] * B)
        tel.flops.append(flops.tolist())
        tel.full_flops.append(float(P * L * layer_c))
        if gating:
            row_depth = passes_done.clone()
        return logits, row_depth

    @staticmethod
    def _graphed_fn(ad, key, fn, args, pos):
        """Run a pure-tensor scoring function as a CUDA graph when the graph proxy is active."""
        if hasattr(ad, "run") and getattr(ad, "cache", None) is not None:
            return ad.run(key, fn, args, pos)
        return fn(*args)

    def _score_fn(self, layer, stage, union):
        def f(cur, prev, up, un, hv, hpv):
            u = {} if up is None else {layer: (up, un)}
            feats = self._snap_feats(cur, prev, layer, u)
            feats["state"] = (state_delta(hv, hpv) if hpv is not None
                              else torch.full_like(feats["delta"], 1e3))
            return self._score(feats, stage)
        return f

    def _fast_score_name(self) -> Optional[str]:
        """Score computable by the fused kernel alone (dense snapshot, pure mcfg mode)."""
        if self.config.mode != "mcfg" or self.adapter.is_moe or not self.use_kernel:
            return None
        name = self.calib.score if self.config.score == "auto" else self.config.score
        if name in ("ternary", "binary"):
            return "ternary" if self.signed else "binary"
        return "delta" if name == "delta" else None

    def _snap_feats(self, cur: SnapAct, prev: SnapAct, layer: int, union) -> Dict[str, torch.Tensor]:
        name = self._fast_score_name()
        if name is not None and cur.act.is_cuda:
            from .kernels.gate_fused import gate_scores
            nov, delta, _ = gate_scores(cur.act, prev.act, self._thr(layer), 0.0, False, self.signed)
            return {name if name != "delta" else ("ternary" if self.signed else "binary"): nov, "delta": delta}
        return snapshot_scores(cur, prev, self._thr(layer), self.signed, *union.get(layer, (None, None)))

    # ------------------------------------------------------------------ small utils
    def _patience(self, quiet: torch.Tensor, active: torch.Tensor, q_local: torch.Tensor) -> torch.Tensor:
        """Update per-row quiet counters; return local mask of rows reaching ``patience``."""
        cur = quiet.index_select(0, active)
        cur = torch.where(q_local, cur + 1, torch.zeros_like(cur))
        quiet[active] = cur
        return cur >= max(1, self.config.patience)

    @staticmethod
    def _select_resume(resume: dict, keep: torch.Tensor) -> dict:
        kidx = keep.nonzero(as_tuple=True)[0]
        n = keep.numel()
        out = {}
        for k, v in resume.items():
            if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == n:
                out[k] = v.index_select(0, kidx)
            elif isinstance(v, torch.Tensor) and v.dim() > 1 and v.shape[0] % n == 0 and k in ("flat",):
                out[k] = v.view(n, -1, v.shape[-1]).index_select(0, kidx).reshape(-1, v.shape[-1])
            else:
                out[k] = v
        return out

    def _upd_union(self, union, layer, snap: SnapAct):
        u = union.get(layer, (None, None))
        up, un = update_union(snap, self._thr(layer), self.signed, u[0], u[1])
        if up is not None:
            union[layer] = (up, un)
