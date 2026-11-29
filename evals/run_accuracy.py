"""Task accuracy at full depth vs gated: GSM8K (exact final answer) and HumanEval (pass@1, greedy).

  python evals/run_accuracy.py MODEL [--n-gsm 64] [--n-he 48] [--batch 8] [--out results/accuracy_<model>.json]

Both configs decode the same prompts in the same batches on the same engine; only the gate differs.
"gated" is the calibration's auto-mode choice for the batch size; when auto mode chose full depth
(``off``), the fastest gated setting it measured is evaluated instead and labelled ``not_deployed`` so
the cost of the rejected setting is visible. Prompts are plain few-shot text (no chat template), so
absolute scores are below each model's published numbers; the comparison is full vs gated.

HumanEval completions are executed in a subprocess (isolated mode, temp dir, 10 s timeout).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import torch

from ash.automode import apply_choice
from ash.calibration import apply_calibration, load_calibration
from ash.cli import bundled_calibration
from ash.config import GateConfig
from ash.loading import default_gate_config, load_model, model_type_of
from ash.spec import resolve_adapter
from ash.wrapper import ASHGenerator

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--n-gsm", type=int, default=64)
ap.add_argument("--n-he", type=int, default=32)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--gsm-tokens", type=int, default=192)
ap.add_argument("--he-tokens", type=int, default=None, help="default 1536 with the chat format, 320 raw")
ap.add_argument("--out")
ap.add_argument("--raw-humaneval", action="store_true", help="never use the chat template for HumanEval")
a = ap.parse_args()
short = a.model.rstrip("/").split("/")[-1]
out_path = a.out or f"results/accuracy_{short}.json"
t0 = time.time()
log = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)

model, tok = load_model(a.model)
ad = resolve_adapter(model)
cal_path = bundled_calibration(a.model)
cal = load_calibration(cal_path)
apply_calibration(ad, cal)
base = default_gate_config(model_type_of(model), a.model)
am = cal.info.get("automode") or {}

configs = {"full": GateConfig(**{**base.__dict__, "mode": "off"})}
choice_cfg = apply_choice(base, am, a.batch)
label = "auto_choice"
if choice_cfg.mode == "off":
    gated = [r for r in am.get("results", []) if r["mode"] != "off"]
    b = str(min((int(k) for k in gated[0]["ms_per_token"]), key=lambda k: abs(k - a.batch))) if gated else None
    if gated:
        fastest = min(gated, key=lambda r: r["ms_per_token"][b])
        ch = {k: v for k, v in fastest.items() if k in ("mode", "kv_policy", "chunk", "thresholds", "use_mid", "use_stage0")}
        choice_cfg = apply_choice(base, {"choice": {a.batch: ch}}, a.batch)
        label = "not_deployed_fastest"
configs["gated"] = choice_cfg
log("configs:", {k: v.mode for k, v in configs.items()}, "gated =", label)

eos = tok.eos_token_id
pad = tok.pad_token_id if tok.pad_token_id is not None else (eos if eos is not None else 0)


def batched_generate(gen, prompts, max_new):
    outs, passes, ms = [], [], []
    for i in range(0, len(prompts), a.batch):
        chunk = prompts[i:i + a.batch]
        enc = [tok(p, add_special_tokens=True).input_ids for p in chunk]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), pad, dtype=torch.long)
        mask = torch.zeros((len(enc), L), dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, L - len(e):] = torch.tensor(e)
            mask[j, L - len(e):] = 1
        r = gen.generate(ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_new, eos_token_id=eos)
        for j in range(len(enc)):
            outs.append(tok.decode(r.sequences[j, L:], skip_special_tokens=True))
        s = r.telemetry.summary()
        passes.append(s.get("avg_passes", float("nan")))
        ms.append(s.get("decode_ms_per_step", float("nan")))
    return outs, sum(passes) / len(passes), sum(ms) / len(ms)


# ------------------------------------------------------------------ GSM8K
from datasets import load_dataset

train = load_dataset("openai/gsm8k", "main", split="train").select(range(4))
shots = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train)
gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n_gsm))
num = re.compile(r"-?\d[\d,]*\.?\d*")


def gsm_answer(text):
    text = text.split("\nQuestion:")[0]
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    cand = m.group(1) if m else (num.findall(text) or [""])[-1]
    return cand.replace(",", "").rstrip(".")


def gold(r):
    return r["answer"].split("####")[-1].strip().replace(",", "")


# ------------------------------------------------------------------ HumanEval
he = load_dataset("openai/openai_humaneval", split="test").select(range(a.n_he))
STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\n```"]


FENCE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def he_program(r, completion):
    """Chat-tuned models often close the prompt's code and write the function in a fenced block;
    if such a block defines the entry point, test it (with the prompt's imports). Otherwise test the
    plain continuation, cut at the usual stop sequences. The same rule applies to every config."""
    for block in FENCE.findall(completion):
        if f"def {r['entry_point']}" in block:
            imports = "\n".join(l for l in r["prompt"].splitlines() if l.startswith(("import ", "from ")))
            return imports + "\n" + block
    for s in STOPS:
        k = completion.find(s)
        if k != -1:
            completion = completion[:k]
    return r["prompt"] + completion


# These base checkpoints use raw HumanEval prompts even if their tokenizer ships a template.
CHAT = (short not in {"TML-d24-varloop-research", "huginn-0125"}
        and bool(getattr(tok, "chat_template", None)) and not a.raw_humaneval)


def he_prompt(r):
    """Chat-tuned models get the problem as a chat message (they do not continue a bare function body);
    base models get the standard raw prompt."""
    if not CHAT:
        return r["prompt"]
    msg = ("Complete the following Python function. Reply with the complete function in a single "
           "```python code block.\n\n```python\n" + r["prompt"] + "```")
    # Thinking models reason first and then write the code; he_program pulls the function out of the
    # fenced block. A reply cut off by the token budget before any code simply fails, in every config.
    return tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)


def he_pass(r, completion):
    prog = he_program(r, completion) + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        open(f, "w").write(prog)
        try:
            p = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=10)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


res = {"model": a.model, "batch": a.batch, "gated_label": label, "humaneval_format": "chat" if CHAT else "raw",
       "gated_config": {k: getattr(configs["gated"], k) for k in ("mode", "preset", "kv_policy", "chunk", "use_mid", "use_stage0")},
       "n_gsm": a.n_gsm, "n_he": a.n_he, "configs": {}}
texts = {}
for name, cfg in configs.items():
    gen = ASHGenerator(ad, cfg, cal)
    g_out, g_pass, g_ms = batched_generate(gen, [shots + f"Question: {r['question']}\nAnswer:" for r in gsm], a.gsm_tokens)
    g_ok = [gsm_answer(o) == gold(r) for o, r in zip(g_out, gsm)]
    h_out, h_pass, h_ms = batched_generate(gen, [he_prompt(r) for r in he], a.he_tokens or (1536 if CHAT else 320))
    h_ok = [he_pass(r, o) for r, o in zip(he, h_out)]
    texts[name] = (g_out, h_out)
    res["configs"][name] = {"gsm8k_acc": sum(g_ok) / len(g_ok), "humaneval_pass1": sum(h_ok) / len(h_ok),
                            "gsm8k_correct": g_ok, "humaneval_passed": h_ok,
                            "avg_passes_gsm8k": g_pass, "avg_passes_humaneval": h_pass,
                            "ms_per_token_gsm8k": g_ms, "ms_per_token_humaneval": h_ms,
                            "samples": {"gsm8k": g_out[:3], "humaneval": h_out[:3]}}
    log(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["configs"][name].items()
               if not isinstance(v, list)})
    json.dump(res, open(out_path + ".partial", "w"), indent=1)  # final path only once complete (queues test it)

same = lambda x, y: sum(p == q for p, q in zip(x, y)) / len(x)
res["identical_outputs"] = {"gsm8k": same(texts["full"][0], texts["gated"][0]),
                            "humaneval": same(texts["full"][1], texts["gated"][1])}
json.dump(res, open(out_path, "w"), indent=1)
if os.path.exists(out_path + ".partial"):
    os.remove(out_path + ".partial")
log("saved", out_path, res["identical_outputs"])
