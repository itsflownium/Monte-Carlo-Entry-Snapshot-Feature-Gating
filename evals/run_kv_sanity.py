"""Checkpoint 1: does per-token halting with KV carry-forward preserve quality on TML varloop?

Tokens are halted *at random* (content-independent) before pass k+1 with probability q, so any quality
change is caused by the cache handling, not by a good or bad gate. Compared: carry-forward ("fill")
vs leaving deeper slots empty ("mask"), against everyone running all passes (q=0) and everyone
stopping at pass k (q=1). Quality = teacher-forced perplexity through the real decode loop on
WikiText-103 test, GSM8K test (CoT answers) and HumanEval.

  python evals/run_kv_sanity.py thinkingmachines/TML-d24-varloop-research --passes 3 --out results/kv_sanity_tml.json
"""
import argparse, json, math, os, time
import torch
from mcfg.api import teacher_forced_logits
from mcfg.config import GateConfig
from mcfg.data import eval_texts
from mcfg.loading import load_model
from mcfg.spec import resolve_adapter
from mcfg.wrapper import MCFGGenerator

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--out", required=True)
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--per-source", type=int, default=6); ap.add_argument("--len", type=int, default=192)
ap.add_argument("--halt-after", default="", help="comma list of passes to halt after (default: 1..passes-1)")
args = ap.parse_args()
t0 = time.time()
model, tok = load_model(args.model)
ad = resolve_adapter(model)
ev = eval_texts(tok, per_source=args.per_source, max_len=args.len)


def ppl(cfg):
    gen = MCFGGenerator(ad, cfg)
    out = {}
    for src, texts in ev.items():
        nll = n = 0
        for ids in texts:
            pre = ids.shape[1] // 2
            lg, _ = teacher_forced_logits(gen, ids, prefix=pre)
            lp = torch.log_softmax(lg[:, :-1].float(), -1)
            tgt = ids[:, pre:]
            nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item(); n += tgt.numel()
        out[src] = math.exp(nll / n)
    return out


P = args.passes
rows = []
base = ppl(GateConfig(mode="off", max_passes=P))
rows.append({"config": f"all tokens {P} passes (q=0)", "q": 0.0, "halt_after": None, "policy": None, **base})
print(f"[{time.time()-t0:.0f}s] baseline", base, flush=True)
for k in ([int(x) for x in args.halt_after.split(",")] if args.halt_after else range(1, P)):
    for q in (0.25, 0.5, 1.0):
        for policy in ("fill", "mask"):
            cfg = GateConfig(mode="random", max_passes=P, min_passes=1, random_halt_prob=q, random_halt_pass=k,
                             kv_policy=policy, use_stage0=False, use_mid=False)
            r = ppl(cfg)
            rows.append({"config": f"halt after {k} pass(es) w.p. {q}, {policy}", "q": q, "halt_after": k, "policy": policy, **r})
            print(f"[{time.time()-t0:.0f}s]", rows[-1], flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump({"model": args.model, "passes": P, "eval_sources": {k: len(v) for k, v in ev.items()}, "rows": rows},
          open(args.out, "w"))
print("saved", args.out)
