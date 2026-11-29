"""Re-time full depth vs the deployed auto-mode setting with many interleaved repeats.

  python scripts/retime_choice.py MODEL [--batches 1 8] [--repeats 7] [--tokens 32]

Full depth and the gated setting are timed alternately (off, gated, off, gated, ...) on several prompts,
so drift on the machine affects both equally. Also records average passes per token for each run.
Writes results/retime_<model>.json with every sample, medians and min/max.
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
ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
ap.add_argument("--repeats", type=int, default=7)
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--prompts", type=int, default=3)
a = ap.parse_args()
short = a.model.rstrip("/").split("/")[-1]
t0 = time.time()
log = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)

model, tok = load_model(a.model)
ad = resolve_adapter(model)
cal = load_calibration(bundled_calibration(a.model))
apply_calibration(ad, cal)
base = default_gate_config(model_type_of(model), a.model)
am = cal.info["automode"]
prompts = calibration_prompts(tok, n=a.prompts, max_len=128, offset=7)

out = {"model": a.model, "tokens": a.tokens, "repeats": a.repeats, "batches": {}}
with torch.no_grad():
    for b in a.batches:
        cfgs = {"full": GateConfig(**{**base.__dict__, "mode": "off"}), "gated": apply_choice(base, am, b)}
        gens = {k: ASHGenerator(ad, c, cal) for k, c in cfgs.items()}
        samples = {k: [] for k in gens}
        passes = {k: [] for k in gens}
        for p in prompts:
            ids = p[:, :128].expand(b, -1).contiguous()
            for g in gens.values():
                g.generate(ids, max_new_tokens=4)  # warm-up / graph capture
            for _ in range(a.repeats):
                for k, g in gens.items():
                    r = g.generate(ids, max_new_tokens=a.tokens)
                    s = r.telemetry.summary()
                    samples[k].append(s["decode_ms_per_step"])
                    passes[k].append(s["avg_passes"])
        row = {"gated_config": {k: getattr(cfgs["gated"], k) for k in ("mode", "preset", "kv_policy", "chunk", "use_mid", "use_stage0")}}
        for k in gens:
            row[k] = {"median_ms": statistics.median(samples[k]), "min_ms": min(samples[k]), "max_ms": max(samples[k]),
                      "avg_passes": sum(passes[k]) / len(passes[k]), "samples_ms": samples[k]}
        row["speedup_median"] = 1 - row["gated"]["median_ms"] / row["full"]["median_ms"]
        row["pass_reduction"] = 1 - row["gated"]["avg_passes"] / row["full"]["avg_passes"]
        out["batches"][b] = row
        log(f"batch {b}: full {row['full']['median_ms']:.1f} ms ({row['full']['min_ms']:.1f}-{row['full']['max_ms']:.1f}), "
            f"gated {row['gated']['median_ms']:.1f} ms ({row['gated']['min_ms']:.1f}-{row['gated']['max_ms']:.1f}); "
            f"faster by {100 * row['speedup_median']:.1f}% with {100 * row['pass_reduction']:.1f}% fewer passes")
json.dump(out, open(f"results/retime_{short}.json", "w"), indent=1)
log("saved", f"results/retime_{short}.json")
