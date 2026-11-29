"""Is Inkling 2 Mini's graph-vs-eager disagreement numerical (bf16 near-tie) or a graph-path bug?

  python scripts/inkling_graph_diag.py [model] > logs/inkling_graph_diag.log

For max_passes 3 (what Inkling is trained for) and 5 (what test_graph_mode_matches_eager uses):
1. free greedy generation in eager and graph mode: first differing token, and the eager top-2 logit gap there;
2. teacher-forced on the SAME sequence, eager vs graph vs the model's own forward: per-step max |diff| and
   argmax agreement. If graph-vs-eager is about the size of eager-vs-model (the bf16 noise floor), it's noise.
Writes results/inkling_graph_diag.json.
"""
import json
import sys
import time

import torch

from ash.api import teacher_forced_logits
from ash.config import GateConfig
from ash.spec import resolve_adapter
from ash.wrapper import ASHGenerator

NAME = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling-2-Mini"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:.0f}s]", *a, flush=True)

from transformers import AutoModelForMultimodalLM, AutoTokenizer
model = AutoModelForMultimodalLM.from_pretrained(NAME, dtype=torch.bfloat16, device_map="cuda").eval()
tok = AutoTokenizer.from_pretrained(NAME)
ad = resolve_adapter(model)
prompts = ["Water boils at 100 degrees Celsius because",
           "The quick brown fox jumps over the lazy dog. In 1969, the first",
           "def fibonacci(n):"]
out = {"model": NAME, "runs": []}

with torch.no_grad():
    for P in (3, 5):
        for text in prompts:
            ids = tok(text, return_tensors="pt").input_ids.cuda()
            gens = {g: ASHGenerator(ad, GateConfig(mode="off", max_passes=P, cuda_graphs=g)) for g in (False, True)}
            e = gens[False].generate(ids, max_new_tokens=24, return_logits=True)
            g = gens[True].generate(ids, max_new_tokens=24)
            n0 = ids.shape[1]
            es, gs = e.sequences[0, n0:], g.sequences[0, n0:]
            diff = (es != gs).nonzero()
            first = int(diff[0]) if len(diff) else None
            gap = None
            if first is not None:
                top2 = e.logits[first][0].topk(2).values
                gap = float(top2[0] - top2[1])
            # teacher-forced on the eager sequence: no divergence, so every step is comparable
            seq = e.sequences
            pre = n0
            le = teacher_forced_logits(gens[False], seq, prefix=pre)[0][0].float()
            lg = teacher_forced_logits(gens[True], seq, prefix=pre)[0][0].float()
            ref = ad.reference_forward(seq, P)[0, pre - 1:].float()
            assert le.shape == lg.shape == ref.shape, (le.shape, lg.shape, ref.shape)
            r = {
                "passes": P, "prompt": text,
                "free_gen_agree": float((es == gs).float().mean()),
                "first_diff_step": first, "eager_top2_gap_at_first_diff": gap,
                "tf_graph_vs_eager_maxdiff": float((lg - le).abs().max()),
                "tf_eager_vs_model_maxdiff": float((le - ref).abs().max()),
                "tf_graph_vs_model_maxdiff": float((lg - ref).abs().max()),
                "tf_argmax_agree_graph_eager": float((lg.argmax(-1) == le.argmax(-1)).float().mean()),
                "eager_text": tok.decode(es), "graph_text": tok.decode(gs),
            }
            out["runs"].append(r)
            log({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "text" not in k})

worst_ratio = max(r["tf_graph_vs_eager_maxdiff"] / max(r["tf_eager_vs_model_maxdiff"], 1e-6) for r in out["runs"])
out["verdict"] = ("numerical: graph-vs-eager within 1.5x the eager-vs-model bf16 noise floor"
                  if worst_ratio <= 1.5 else
                  f"SUSPECT graph bug: graph-vs-eager diff is {worst_ratio:.1f}x the bf16 noise floor")
out["worst_ratio_to_noise_floor"] = worst_ratio
json.dump(out, open("results/inkling_graph_diag.json", "w"), indent=1)
log("verdict:", out["verdict"])
