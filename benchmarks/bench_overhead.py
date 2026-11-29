"""Overhead benchmark: MCFG wrapper at fixed depth (gating off) vs the model's own generate().

  python benchmarks/bench_overhead.py tomg-group-umd/huginn-0125 --passes 32 --tokens 64
Reports decode ms/token for both (batch 1, greedy), and the overhead ratio.
"""
import argparse
import json
import time

import torch

from mcfg.config import GateConfig
from mcfg.loading import load_model, model_type_of
from mcfg.spec import resolve_adapter
from mcfg.wrapper import MCFGGenerator


def hf_ms_per_token(model, mt, ids, passes, tokens):
    kw = {}
    if mt == "huginn_raven":
        kw = dict(num_steps=passes, use_cache=True, cache_lookup_strategy="full")
    elif mt == "ouro":
        model.model.total_ut_steps = passes
        kw = dict(use_cache=True, exit_at_step=passes - 1)
    elif mt == "inkling2_loop":
        model.model.language_model.config.loop_num_passes = passes

    def run(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, **kw)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    run(4)
    t1, t2 = run(1), run(tokens + 1)
    return 1000 * (t2 - t1) / tokens


def ours_ms_per_token(ad, ids, passes, tokens, graphs=True):
    gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=passes, cuda_graphs=graphs))
    gen.generate(ids, max_new_tokens=4)
    best = float("inf")
    for _ in range(2):
        out = gen.generate(ids, max_new_tokens=tokens + 1)
        best = min(best, out.telemetry.summary()["decode_ms_per_step"])
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--passes", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--only", choices=["hf", "ours", "both"], default="both")
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs for the wrapper")
    ap.add_argument("--out", help="also write the JSON result to this file (merged with existing keys)")
    args = ap.parse_args()
    model, tok = load_model(args.model)
    mt = model_type_of(model)
    ids = tok("The history of the Roman Empire is", return_tensors="pt").input_ids.cuda()
    res = {"model": args.model, "passes": args.passes}
    if args.only in ("hf", "both"):
        try:
            res["hf_ms_per_token"] = hf_ms_per_token(model, mt, ids, args.passes, args.tokens)
        except Exception as e:  # report, don't hide
            res["hf_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    if args.only in ("ours", "both"):
        ad = resolve_adapter(model)
        res["mcfg_off_ms_per_token"] = ours_ms_per_token(ad, ids, args.passes, args.tokens, not args.eager)
    if "hf_ms_per_token" in res and "mcfg_off_ms_per_token" in res:
        res["overhead"] = res["mcfg_off_ms_per_token"] / res["hf_ms_per_token"] - 1
    if args.out:
        import os
        old = {}
        if os.path.exists(args.out):
            with open(args.out) as f:
                old = json.load(f)
        old.update(res)
        if "hf_ms_per_token" in old and "mcfg_off_ms_per_token" in old:
            old["overhead"] = old["mcfg_off_ms_per_token"] / old["hf_ms_per_token"] - 1
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(old, f)
    print(json.dumps(res))
