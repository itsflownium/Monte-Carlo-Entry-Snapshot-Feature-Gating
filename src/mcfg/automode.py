""""Never worse" automatic mode selection (plan Fix L).

For each candidate mode (off, mcfg with fill / mask KV, hybrid, stage-0 only, chunked mcfg) measure
* quality: teacher-forced perplexity on held-out text through the *real gated decode loop* (so KV
  carry-forward effects are included), relative to fixed full depth;
* speed: decode ms/token with ``generate`` at each batch size;
then pick, per batch size, the fastest mode whose perplexity ratio is within the preset tolerance and
which is actually faster than ``off``. If nothing qualifies the choice is ``off``: MCFG then does
nothing rather than make the model slower or worse.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Sequence

import torch

from .api import teacher_forced_logits
from .config import GateConfig, Thresholds
from .wrapper import Calibration, MCFGGenerator

PRESET_PPL_TOL = {"conservative": 0.005, "balanced": 0.01, "fast": 0.03}
DEFAULT_CANDIDATES = [
    ("off", {}),
    ("mcfg", {"kv_policy": "fill"}),
    ("mcfg", {"kv_policy": "mask"}),
    ("hybrid", {"kv_policy": "fill"}),
    ("stage0", {"kv_policy": "fill"}),
    ("mcfg", {"kv_policy": "fill", "chunk": 4}),
    # leaner cascades: fewer host round-trips per decision (matters at batch 1 on small / shallow models)
    ("mcfg", {"kv_policy": "fill", "use_mid": False}),
    ("mcfg", {"kv_policy": "fill", "use_mid": False, "use_stage0": False}),
]


def _cfg(base: GateConfig, mode: str, extra: dict) -> GateConfig:
    c = copy.deepcopy(base)
    c.mode = mode
    c.thresholds = Thresholds()  # let the generator pull calibrated thresholds for mode:preset
    for k, v in extra.items():
        setattr(c, k, v)
    return c


THRESHOLD_PRESETS = ("conservative", "balanced", "fast")


@torch.no_grad()
def eval_quality(gen: MCFGGenerator, texts: Sequence[torch.Tensor]) -> Dict[str, float]:
    nll, n, passes = 0.0, 0, []
    for ids in texts:
        T = ids.shape[1]
        prefix = max(1, T // 2)
        logits, tel = teacher_forced_logits(gen, ids, prefix=prefix)
        tgt = ids[:, prefix:]
        lp = torch.log_softmax(logits[:, :-1].float(), -1)
        nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item()
        n += tgt.numel()
        passes += [p for row in tel.passes for p in row]
    return {"ppl": math.exp(nll / max(1, n)), "avg_passes": sum(passes) / max(1, len(passes))}


@torch.no_grad()
def eval_speed(gen: MCFGGenerator, prompt: torch.Tensor, batch: int, new_tokens: int, repeats: int = 2) -> float:
    ids = prompt.expand(batch, -1).contiguous()
    gen.generate(ids, max_new_tokens=4)  # warm-up
    best = float("inf")
    for _ in range(repeats):
        out = gen.generate(ids, max_new_tokens=new_tokens)
        best = min(best, out.telemetry.summary().get("decode_ms_per_step", float("inf")))
    return best


def select_mode(adapter, calibration: Optional[Calibration], texts: Sequence[torch.Tensor],
                base: GateConfig, batch_sizes: Sequence[int] = (1,), new_tokens: int = 32,
                candidates=DEFAULT_CANDIDATES, speed_margin: float = 0.03) -> dict:
    tol = PRESET_PPL_TOL[base.preset]
    results = []
    for mode, extra in candidates:
        if mode == "hybrid" and (calibration is None or calibration.hybrid is None):
            continue
        if mode != "off" and calibration is None:
            continue
        # gated modes are tried with every calibrated threshold set: a stricter set may be the fastest one
        # that still meets *this* preset's quality tolerance
        for tp in (THRESHOLD_PRESETS if mode != "off" else (base.preset,)):
            if mode != "off" and f"{'mcfg' if mode in ('stage0', 'random') else mode}:{tp}" not in calibration.thresholds:
                continue
            cfg = _cfg(base, mode, dict(extra, preset=tp))
            gen = MCFGGenerator(adapter, cfg, calibration)
            q = eval_quality(gen, texts)
            sp = {b: eval_speed(gen, texts[0][:, : max(2, texts[0].shape[1] // 2)], b, new_tokens) for b in batch_sizes}
            row = {"mode": mode, **extra, **q, "ms_per_token": sp}
            if mode != "off":
                row["thresholds"] = tp
            results.append(row)
    off = next(r for r in results if r["mode"] == "off")
    choice = {}
    for b in batch_sizes:
        ok = [r for r in results if r["mode"] != "off"
              and r["ppl"] <= off["ppl"] * (1 + tol)
              and r["ms_per_token"][b] < off["ms_per_token"][b] * (1 - speed_margin)]
        best = min(ok, key=lambda r: r["ms_per_token"][b]) if ok else off
        choice[b] = {k: v for k, v in best.items() if k in ("mode", "kv_policy", "chunk", "thresholds", "use_mid", "use_stage0")}
    for r in results:
        r["ppl_ratio"] = r["ppl"] / off["ppl"]
    return {"preset": base.preset, "tolerance": tol, "results": results, "choice": choice}


def apply_choice(base: GateConfig, report: dict, batch: int) -> GateConfig:
    """Config for a batch size from a select_mode report (nearest measured batch size)."""
    keys = sorted(int(k) for k in report["choice"])
    b = min(keys, key=lambda k: abs(k - batch))
    ch = report["choice"][b] if b in report["choice"] else report["choice"][str(b)]
    extra = {k: v for k, v in ch.items() if k not in ("mode", "thresholds")}
    if "thresholds" in ch:
        extra["preset"] = ch["thresholds"]  # threshold set; the quality tolerance it was chosen under is the report's
    return _cfg(base, ch["mode"], extra)
