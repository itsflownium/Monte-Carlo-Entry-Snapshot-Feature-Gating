"""Checkpoint 2: does MCFG novelty beat cheap baselines? (out-of-sample, matched false-stop rate)

For one model:
  variants   importance-sampled snapshot (default, r~0.1), uniform-sampled (sentinel_ratio=0), exact (r=1.0)
  methods    MCFG cascade (mcfg, hybrid) per variant; every single-score baseline (see mcfg.baselines)
Thresholds are fit on the calibration pool; false-stop rate, compute and passes are measured on
benchmark texts (WikiText-103 test, GSM8K test, HumanEval) that never touch calibration.

  python evals/run_pilot.py ByteDance/Ouro-1.4B-Thinking --out results/pilot_ouro14.json
"""
import argparse, copy, json, math, os, sys, time
import torch
from mcfg.baselines import compare
from mcfg.calibration import Calibrator, auroc
from mcfg.config import PRESET_RECALL
from mcfg.data import calibration_prompts, eval_texts
from mcfg.gate import HybridScorer
from mcfg.loading import default_gate_config, load_model, model_type_of
from mcfg.spec import resolve_adapter

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=36); ap.add_argument("--len", type=int, default=384)
ap.add_argument("--eval-per-source", type=int, default=8); ap.add_argument("--eval-len", type=int, default=256)
ap.add_argument("--variants", default="importance,uniform,exact")
args = ap.parse_args()
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:.0f}s]", *a, flush=True)


def mcfg_scores(data, cal, calib, mode):
    if mode == "mcfg":
        s1 = data["entry_" + cal.score]
        sm = data.get("mid_" + cal.score) if calib.mid is not None else None
        s0 = data["state"] if cal.score0 == "state" else data["s0_" + cal.score0]
        return s0, s1, sm
    hs = HybridScorer.from_dict({**cal.hybrid, "features": ["entry_" + f for f in cal.hybrid["features"]]})
    s1 = hs({f: data[f] for f in hs.features})
    sm = hs({f: data[f.replace("entry_", "mid_")] for f in hs.features}) if calib.mid is not None else None
    h0 = cal.hybrid0
    if h0:
        hs0 = HybridScorer.from_dict(h0)
        s0 = hs0({f: (data["state"] if f == "state" else data["s0_" + f]) for f in h0["features"]})
    else:
        s0 = data["state"]
    return s0, s1, sm


res = {"model": args.model, "variants": {}, "baselines": None}
evals = None
for vname in args.variants.split(","):
    model, tok = load_model(args.model)
    mt = model_type_of(model)
    ad = resolve_adapter(model)
    cfg = default_gate_config(mt, args.model)
    if vname == "uniform":
        cfg.sentinel_ratio = 0.0
    elif vname == "exact":
        cfg.sample_frac = 1.0
    if evals is None:
        ev = eval_texts(tok, per_source=args.eval_per_source, max_len=args.eval_len)
        evals = [x for v in ev.values() for x in v]
        res["eval_sources"] = {k: len(v) for k, v in ev.items()}
    cal_prompts = calibration_prompts(tok, n=args.n, max_len=args.len)
    calib = Calibrator(ad, cfg, n_min=2000)
    cal = calib.run(cal_prompts)
    data_cal = calib.data
    data_ev = calib.collect(evals)
    lc = ad.layer_cost(512)
    layer = lc["attn"] + lc["mlp"]
    k0 = ad.snap_k[0]
    snap = lc["attn"] + lc["mlp"] * k0 / ad.mlp_width[0]
    mid_waste = 0.0
    if calib.mid is not None:
        km = ad.snap_k[calib.mid]
        mid_waste = (calib.mid - 1) * layer + lc["mlp"] * (1 - k0 / ad.mlp_width[0]) + lc["attn"] + lc["mlp"] * km / ad.mlp_width[calib.mid]
    costs = dict(layer=layer, L=ad.n_core, snap=snap, mid_waste=mid_waste)
    still = data_ev["still"]
    lo = max(cfg.min_passes - 1, 0)
    v = {"score": cal.score, "score0": cal.score0, "snap_k": cal.snap_k, "auroc_cal": cal.info["auroc"],
         "auroc_eval": {k[6:]: auroc(data_ev[k][:, lo:], still[:, lo:].bool()) for k in data_ev if k.startswith("entry_")},
         "still_rate_eval": still.mean(0).tolist(), "n_eval_tokens": int(still.shape[0])}
    for mode in ("mcfg", "hybrid"):
        if mode == "hybrid" and cal.hybrid is None:
            continue
        s0, s1, sm = mcfg_scores(data_ev, cal, calib, mode)
        for preset in PRESET_RECALL:
            th = cal.thresholds[f"{mode}:{preset}"]
            t = torch.tensor([[th["tau_0"], th["tau_low"], th["tau_high"], th["tau_mid"]]], device=s1.device)
            fh, cost, ps = calib.simulate(s0, s1, sm, still, t, cfg.max_passes, costs)
            v[f"{mode}:{preset}"] = {"false_halt": float(fh[0]), "cost_ratio": float(cost[0] / (layer * ad.n_core * cfg.max_passes)),
                                     "avg_passes": float(ps[0]), "sim_cal": cal.info["sim"][f"{mode}:{preset}"]}
    res["variants"][vname] = v
    log(vname, "eval:", {k: (round(x["cost_ratio"], 3), round(x["false_halt"], 3)) for k, x in v.items() if ":" in k})
    if vname == "importance":
        methods = ["state", "b_cosine", "s0_ouro_exit", "s0_msg", "b_kl_prev", "b_entropy", "b_entropy_diff", "b_unconf",
                   "b_argmax_changed", "entry_" + cal.score]
        res["baselines"] = compare(data_cal, data_ev, cfg, costs, ad.coda_cost(512), PRESET_RECALL, methods)
        log("baselines:", {m: (round(r["auroc_eval"], 3), round(r["balanced"]["cost_ratio"], 3)) for m, r in res["baselines"].items()})
    res["gate"] = {k: getattr(cfg, k) for k in ("min_passes", "max_passes", "patience", "check_every")}
    del model, ad, calib, data_cal, data_ev
    torch.cuda.empty_cache()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o))
log("saved", args.out)
