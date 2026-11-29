"""Calibrate one model end-to-end (Phase 1 steps 5-6):
calibration -> save JSON -> auto mode selection -> gated-output smoke check -> report.

  python scripts/calibrate_model.py tomg-group-umd/huginn-0125 --n 30 --len 256
"""
import argparse
import json
import math
import os
import time

import torch

from mcfg.automode import eval_quality, select_mode
from mcfg.calibration import Calibrator, save_calibration
from mcfg.data import calibration_prompts
from mcfg.loading import default_gate_config, load_model, model_type_of
from mcfg.spec import resolve_adapter
from mcfg.api import verify_equivalence
from mcfg.wrapper import MCFGGenerator

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--n", type=int, default=36)
ap.add_argument("--len", type=int, default=384)
ap.add_argument("--n-min", type=int, default=2000)
ap.add_argument("--out", default="src/mcfg/calibrations")
ap.add_argument("--hold-n", type=int, default=6)
ap.add_argument("--hold-len", type=int, default=128)
args = ap.parse_args()

t0 = time.time()
model, tok = load_model(args.model)
mt = model_type_of(model)
ad = resolve_adapter(model)
cfg = default_gate_config(mt, args.model)
print(f"[{time.time()-t0:.0f}s] loaded {args.model} ({mt}); gate defaults {cfg.min_passes}..{cfg.max_passes}", flush=True)
eq = verify_equivalence(ad, passes=(1, cfg.max_passes), T=12, vocab=min(30000, getattr(tok, "vocab_size", 30000)))
print(f"[{time.time()-t0:.0f}s] equivalence ok: {json.dumps({k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in eq.items()})}", flush=True)

prompts = calibration_prompts(tok, n=args.n, max_len=args.len)
print(f"[{time.time()-t0:.0f}s] {len(prompts)} calibration prompts, {sum(p.shape[1] for p in prompts)} tokens", flush=True)
cal = Calibrator(ad, cfg, n_min=args.n_min).run(prompts)
cal.info["model"] = args.model
cal.info["gate_defaults"] = {k: getattr(cfg, k) for k in ("min_passes", "max_passes", "sample_frac", "patience", "check_every")}
cal.info["equivalence"] = eq
print(f"[{time.time()-t0:.0f}s] calibrated: score={cal.score} score0={cal.score0} snap_k={cal.snap_k}", flush=True)
print("  auroc:", {k: round(v, 3) for k, v in cal.info["auroc"].items() if not (isinstance(v, float) and math.isnan(v))}, flush=True)
print("  hybrid auroc:", cal.info.get("hybrid_auroc"), flush=True)
print("  still-thinking rate by pass:", [round(x, 3) for x in cal.info["still_rate_by_pass"]], flush=True)
for k, v in cal.info["sim"].items():
    print(f"  sim {k}: {v}", flush=True)

# hold-out (disjoint slice of the calibration pool) for auto mode + smoke check
hold = calibration_prompts(tok, n=args.hold_n, max_len=args.hold_len, offset=7)
rep = select_mode(ad, cal, hold, cfg, batch_sizes=(1, 8), new_tokens=16)
cal.info["automode"] = rep
print(f"[{time.time()-t0:.0f}s] auto mode choice: {rep['choice']}", flush=True)
for r in rep["results"]:
    print(f"  {r['mode']:7s} kv={r.get('kv_policy','-'):4s} chunk={r.get('chunk',1)}  ppl={r['ppl']:.3f} (x{r['ppl_ratio']:.4f})  "
          f"passes={r['avg_passes']:.2f}  ms/tok={ {b: round(v, 1) for b, v in r['ms_per_token'].items()} }", flush=True)

# smoke: greedy text with the balanced preset looks sane
gen = MCFGGenerator(ad, cfg, cal)
ids = tok("The history of the Roman Empire", return_tensors="pt").input_ids.cuda()
out = gen.generate(ids, max_new_tokens=40)
txt = tok.decode(out.sequences[0, ids.shape[1]:])
cal.info["smoke"] = {"text": txt, "telemetry": out.telemetry.summary()}
print("  smoke:", repr(txt[:200]), out.telemetry.summary(), flush=True)

os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, args.model.split("/")[-1] + ".json")
save_calibration(cal, path)
print(f"[{time.time()-t0:.0f}s] saved {path}", flush=True)
