"""Batch-8 timing with one repeated prompt vs eight different prompts (full depth vs deployed setting).

  python scripts/retime_mixed.py MODEL [--repeats 5] [--tokens 32] [--groups 3]

The other timings in this repo build a batch of 8 by repeating one prompt, so every row makes the same
halting decisions. Here each group of 8 held-out prompts (128 tokens each, no padding) is timed both ways:
"repeated" (the group's first prompt x 8) and "mixed" (all 8 prompts). Full depth and the gated setting
are timed alternately so drift affects both. Batch 1 is timed on the same first prompts for reference.
Writes results/retime_mixed_<model>_<gpu>.json with every sample and the medians.
"""
import argparse
import json
import statistics
import time

import torch

from ash.automode import apply_choice
from ash.calibration import apply_calibration, load_calibration
from ash.cli import bundled_calibration
from ash.config import GateConfig
from ash.data import calibration_prompts
from ash.loading import default_gate_config, load_model, model_type_of
from ash.spec import resolve_adapter
from ash.wrapper import ASHGenerator

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--groups", type=int, default=3)
ap.add_argument("--len", type=int, default=128)
a = ap.parse_args()
short = a.model.rstrip("/").split("/")[-1]
gpu = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace(" ", "-")
t0 = time.time()
log = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)

model, tok = load_model(a.model)
ad = resolve_adapter(model)
cal = load_calibration(bundled_calibration(a.model))
apply_calibration(ad, cal)
base = default_gate_config(model_type_of(model), a.model)
am = cal.info["automode"]

need = 8 * a.groups
raw = calibration_prompts(tok, n=3 * need, max_len=a.len, offset=7)  # thirds: prose, CoT, code
per = (3 * need + 2) // 3
kinds = [[p for p in raw[i * per:(i + 1) * per] if p.shape[1] >= a.len] for i in range(3)]
pool = [p for trio in zip(*kinds) for p in trio]  # interleave so each batch of 8 mixes the three domains
assert len(pool) >= need, f"only {len(pool)} prompts of {a.len} tokens"
groups = [[p[:, : a.len] for p in pool[8 * g: 8 * g + 8]] for g in range(a.groups)]


def time_pair(gens, ids):
    for g in gens.values():
        g.generate(ids, max_new_tokens=4)  # warm-up / graph capture
    samples = {k: [] for k in gens}
    passes = {k: [] for k in gens}
    for _ in range(a.repeats):
        for k, g in gens.items():
            s = g.generate(ids, max_new_tokens=a.tokens).telemetry.summary()
            samples[k].append(s["decode_ms_per_step"])
            passes[k].append(s["avg_passes"])
    return samples, passes


def summarize(samples, passes):
    row = {k: {"median_ms": statistics.median(samples[k]), "min_ms": min(samples[k]), "max_ms": max(samples[k]),
               "avg_passes": sum(passes[k]) / len(passes[k]), "samples_ms": samples[k]} for k in samples}
    row["speedup_median"] = 1 - row["gated"]["median_ms"] / row["full"]["median_ms"]
    row["pass_reduction"] = 1 - row["gated"]["avg_passes"] / row["full"]["avg_passes"]
    return row


out = {"model": a.model, "gpu": torch.cuda.get_device_name(0), "tokens": a.tokens, "repeats": a.repeats,
       "groups": a.groups, "prompt_len": a.len, "results": {}}
with torch.no_grad():
    for b, kinds in ((1, ["single"]), (8, ["repeated", "mixed"])):
        gated_cfg = apply_choice(base, am, b)
        if gated_cfg.mode == "off":
            log(f"batch {b}: auto mode keeps full depth; skipped")
            continue
        gens = {"full": ASHGenerator(ad, GateConfig(**{**base.__dict__, "mode": "off"}), cal),
                "gated": ASHGenerator(ad, gated_cfg, cal)}
        for kind in kinds:
            samples = {"full": [], "gated": []}
            passes = {"full": [], "gated": []}
            for grp in groups:
                ids = torch.cat(grp, 0) if kind == "mixed" else grp[0].expand(b, -1).contiguous()
                s, p = time_pair(gens, ids.cuda())
                for k in samples:
                    samples[k] += s[k]
                    passes[k] += p[k]
            row = summarize(samples, passes)
            row["gated_config"] = {k: getattr(gated_cfg, k) for k in ("mode", "preset", "kv_policy", "chunk", "use_mid", "use_stage0")}
            out["results"][f"b{b}_{kind}"] = row
            log(f"batch {b} {kind}: full {row['full']['median_ms']:.1f} ms, gated {row['gated']['median_ms']:.1f} ms; "
                f"faster by {100 * row['speedup_median']:.1f}% with {100 * row['pass_reduction']:.1f}% fewer passes")
            json.dump(out, open(f"results/retime_mixed_{short}_{gpu}.json", "w"), indent=1)
log("saved", f"results/retime_mixed_{short}_{gpu}.json")
