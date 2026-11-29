"""Phase 3 acceptance on a real model: GPTQ + GGUF exports -> reload -> equivalence vs the quantized model's
own forward -> perplexity vs bf16 -> gated generation smoke. Writes results/quant_<name>.json."""
import json, math, os, sys, time
import torch
from mcfg.api import teacher_forced_logits, verify_equivalence
from mcfg.calibration import apply_calibration, load_calibration
from mcfg.cli import bundled_calibration
from mcfg.config import GateConfig
from mcfg.data import eval_texts
from mcfg.loading import default_gate_config, load_model, model_type_of
from mcfg.quant import export_model
from mcfg.quant.gguf import load_gguf
from mcfg.quant.gptq import load_gptq
from mcfg.spec import resolve_adapter
from mcfg.wrapper import MCFGGenerator

name = sys.argv[1]; short = name.split("/")[-1]; out_path = f"results/quant_{short}.json"
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:.0f}s]", *a, flush=True)
res = {"model": name, "formats": {}}


def evaluate(model, tok, cal, label):
    ad = resolve_adapter(model)
    if cal is not None:
        apply_calibration(ad, cal)
    eq = verify_equivalence(ad, passes=(1, 2), T=12, vocab=1000)
    mt = model_type_of(model)
    cfg = default_gate_config(mt, name)
    # Capturing GPTQ dequantization keeps large temporary buffers for every recurrent pass.
    if label == "gptq":
        cfg.cuda_graphs = False
    ev = eval_texts(tok, per_source=3, max_len=160)
    nll = n = 0
    gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=cfg.max_passes, cuda_graphs=cfg.cuda_graphs))
    for texts in ev.values():
        for ids in texts:
            pre = ids.shape[1] // 2
            lg, _ = teacher_forced_logits(gen, ids, prefix=pre)
            lp = torch.log_softmax(lg[:, :-1].float(), -1); tgt = ids[:, pre:]
            nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item(); n += tgt.numel()
    r = {"equivalence": eq, "ppl_full_depth": math.exp(nll / n), "decode_cuda_graphs": cfg.cuda_graphs}
    if cal is not None:
        g = MCFGGenerator(ad, cfg, cal)
        ids = tok("The history of the Roman Empire", return_tensors="pt").input_ids.cuda()
        o = g.generate(ids, max_new_tokens=32)
        r["smoke"] = {"text": tok.decode(o.sequences[0, ids.shape[1]:]), "telemetry": o.telemetry.summary()}
    r["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    log(label, {k: v for k, v in r.items() if k != "equivalence"})
    return r


m, tok = load_model(name)
cal = load_calibration(bundled_calibration(name))
res["formats"]["bf16"] = evaluate(m, tok, cal, "bf16")
del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

d = export_model(name, "gptq", f"exports/{short}-gptq", say=log)
res["formats"]["gptq_int4"] = {"path": d, "size_gb": sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e9}
m, tok2 = load_gptq(d)
qcal = load_calibration(os.path.join(d, "mcfg_calibration.json"))
res["formats"]["gptq_int4"].update(evaluate(m, tok2, qcal, "gptq"))
del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

for qt, bits in (("q8_0", 8), ("q4_0", 4)):
    p = export_model(name, "gguf", f"exports/{short}-{qt}", bits=bits, say=log)
    m, tok3, gcal = load_gguf(p)
    res["formats"][f"gguf_{qt}"] = {"path": p, "size_gb": os.path.getsize(p) / 1e9, **evaluate(m, tok3, gcal, f"gguf {qt}")}
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
base = res["formats"]["bf16"]["ppl_full_depth"]
for k, v in res["formats"].items():
    v["ppl_ratio_vs_bf16"] = v["ppl_full_depth"] / base
os.makedirs("results", exist_ok=True)
json.dump(res, open(out_path, "w"), indent=1, default=str)
log("saved", out_path, {k: round(v["ppl_ratio_vs_bf16"], 4) for k, v in res["formats"].items()})
