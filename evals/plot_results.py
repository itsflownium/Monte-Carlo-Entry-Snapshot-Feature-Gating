"""Build results/REPORT.md + PNG plots from everything in results/ and src/ash/calibrations/.

  python evals/plot_results.py
"""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
P = os.path.join(R, "plots")
os.makedirs(P, exist_ok=True)
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe6", "axes.axisbelow": True})


def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


short = lambda m: (m or "?").split("/")[-1]
cals = {short(c["info"].get("model")): c for c in load("src/ash/calibrations/*.json")}
bench = {short(b["model"]): b for b in load(f"{R}/bench_*.json")}
pilots = {short(p["model"]): p for p in load(f"{R}/pilot_*.json")}
kvs = {short(k["model"]): k for k in load(f"{R}/kv_sanity_*.json")}
quant = {short(q["model"]): q for q in load(f"{R}/quant_*.json")}
serve = load(f"{R}/serve_*.json")
tests = (load(f"{R}/tests.json") or [None])[0]
md = ["# ASH results", ""]

# ---------------------------------------------------------------- speed
models = sorted(set(bench) | set(cals))
if models:
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.75 * len(models)))
    names = ["own generate()", "ASH fixed depth", "ASH best gated (batch 1)"]
    md += ["## Decode speed (batch 1, ms/token)", "", "| model | own generate() | ASH fixed depth | best gated | gated mode | auto-mode choice |",
           "|---|---|---|---|---|---|"]
    for i, m in enumerate(models):
        b = bench.get(m, {})
        res = (cals.get(m, {}).get("info", {}).get("automode") or {}).get("results", [])
        gated = [r for r in res if r["mode"] != "off" and r["ms_per_token"].get("1")]
        best = min(gated, key=lambda r: r["ms_per_token"]["1"]) if gated else None
        vals = [b.get("hf_ms_per_token"), b.get("ash_off_ms_per_token", b.get("mcfg_off_ms_per_token")), best["ms_per_token"]["1"] if best else None]
        for j, v in enumerate(vals):
            if v:
                ax.barh(i + (j - 1) * 0.26, v, height=0.24, color=S[j], label=names[j] if i == 0 else None)
                ax.text(v, i + (j - 1) * 0.26, f" {v:.0f}", va="center", fontsize=8)
        ch = (cals.get(m, {}).get("info", {}).get("automode") or {}).get("choice", {})
        label = (best or {}).get("mode", "-") + (f" [{best.get('thresholds')}]" if best and best.get("thresholds") else "")
        fmt = lambda v: f"{v:.1f}" if v else "-"
        md.append(f"| {m} | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} | {label} | {ch} |")
    ax.set_yticks(range(len(models)), models)
    ax.set_xlabel("ms per generated token (lower is better)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(f"{P}/speed.png", dpi=150); plt.close(fig)
    md += ["", "![speed](plots/speed.png)", ""]

# ---------------------------------------------------------------- quality vs compute per mode
for m, c in cals.items():
    res = (c["info"].get("automode") or {}).get("results", [])
    if not res:
        continue
    md += [f"### {m}: every mode (held-out text, real gated decode loop)", "",
           "| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |", "|---|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['mode']}{' (kv=' + r['kv_policy'] + ')' if r.get('kv_policy') and r['mode'] != 'off' else ''}"
                  f"{' chunk=' + str(r['chunk']) if r.get('chunk', 1) not in (1, None) else ''} | {r.get('thresholds', '-')} | "
                  f"{r.get('ppl_ratio', float('nan')):.4f} | {r['avg_passes']:.2f} | {r['ms_per_token'].get('1', float('nan')):.1f} | "
                  f"{r['ms_per_token'].get('8', float('nan')):.1f} |")
    md += [f"Auto-mode choice: `{c['info']['automode'].get('choice')}` (tolerance {c['info']['automode'].get('tolerance')})", ""]

# ---------------------------------------------------------------- AUROC
if cals:
    fig, axes = plt.subplots(1, len(cals), figsize=(4.2 * len(cals), 3.6), squeeze=False)
    md += ["## Which signal predicts that another pass helps? (AUROC on calibration tokens)", ""]
    for ax, (m, c) in zip(axes[0], cals.items()):
        a = {k: v for k, v in (c["info"].get("auroc") or {}).items() if v is not None and not (isinstance(v, float) and math.isnan(v))}
        if c["info"].get("hybrid_auroc", {}).get("entry") is not None:
            a["hybrid"] = c["info"]["hybrid_auroc"]["entry"]
        items = sorted(a.items(), key=lambda kv: kv[1])
        cols = [S[1] if (k == "state" or k.startswith("s0_") or k.startswith("b_")) else S[0] for k, _ in items]
        ax.barh([k for k, _ in items], [v - 0.5 for _, v in items], left=0.5, color=cols)
        ax.set_xlim(0.5, 1.0); ax.set_title(m, fontsize=10)
        md.append(f"- **{m}**: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(a.items(), key=lambda kv: -kv[1])))
    fig.tight_layout(); fig.savefig(f"{P}/auroc.png", dpi=150); plt.close(fig)
    md += ["", "![auroc](plots/auroc.png)  (blue = ASH signals, orange = baselines / model's own signals)", ""]

# ---------------------------------------------------------------- Checkpoint 2
if pilots:
    md += ["## Checkpoint 2: ASH vs baselines at matched false-stop rate (out-of-sample)", "",
           "Thresholds fit on the calibration pool; numbers measured on WikiText-103 test + GSM8K test + HumanEval.", ""]
    fig, axes = plt.subplots(1, len(pilots), figsize=(5 * len(pilots), 4.2), squeeze=False)
    for ax, (m, p) in zip(axes[0], pilots.items()):
        rows = []
        for vn, v in p["variants"].items():
            for mode in ("ash", "hybrid"):
                if f"{mode}:balanced" in v:
                    r = v[f"{mode}:balanced"]; rows.append((f"{mode} ({vn})", r["cost_ratio"], r["false_halt"], True))
        for k, r in (p.get("baselines") or {}).items():
            if "balanced" in r and not k.startswith("entry_"):
                rows.append((k, r["balanced"]["cost_ratio"], r["balanced"]["false_halt"], False))
        rows.sort(key=lambda t: t[1])
        ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[S[0] if r[3] else S[1] for r in rows][::-1])
        ax.set_xlabel("compute vs full depth (balanced target)"); ax.set_title(m, fontsize=10)
        md += [f"### {m}", "", "| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |", "|---|---|---|---|"]
        for name, cost, fh, is_m in rows:
            au = "" if is_m else f"{p['baselines'][name].get('auroc_eval', float('nan')):.3f}"
            md.append(f"| {'**' + name + '**' if is_m else name} | {cost:.3f} | {fh:.3f} | {au} |")
        md.append("")
    fig.tight_layout(); fig.savefig(f"{P}/checkpoint2.png", dpi=150); plt.close(fig)
    md += ["![checkpoint2](plots/checkpoint2.png)", ""]

# ---------------------------------------------------------------- Checkpoint 1
if kvs:
    md += ["## Checkpoint 1: KV carry-forward under random halting (perplexity × all-passes baseline)", ""]
    for m, k in kvs.items():
        srcs = [s for s in k["rows"][0] if s not in ("config", "q", "halt_after", "policy")]
        md += [f"### {m} ({k['passes']} passes)", "", "| setting | " + " | ".join(srcs) + " |", "|---" * (len(srcs) + 1) + "|"]
        for r in k["rows"]:
            md.append(f"| {r['config']} | " + " | ".join(f"{r[s] / k['rows'][0][s]:.3f}" for s in srcs) + " |")
        md.append("")

# ---------------------------------------------------------------- Phase 2 / 3 / tests
if serve:
    md += ["## Phase 2: `ash serve` on real models", ""]
    for s in serve:
        u = (s.get("completion") or {}).get("usage", {}).get("ash", {})
        md.append(f"- **{short(s['model'])}**: {'OK' if s.get('ok') else 'FAILED ' + str(s.get('error'))} - completion, chat, streaming; "
                  f"mode {u.get('mode')}, {u.get('avg_passes')} passes/token")
    md.append("")
if quant:
    md += ["## Phase 3: quantized formats (perplexity × bf16, full depth)", "", "| model | format | size GB | ppl × bf16 | equivalence |", "|---|---|---|---|---|"]
    for m, q in quant.items():
        for f, v in q["formats"].items():
            eq = all(e.get("ok") for e in (v.get("equivalence") or {}).values())
            md.append(f"| {m} | {f} | {v.get('size_gb', float('nan')):.2f} | {v.get('ppl_ratio_vs_bf16', float('nan')):.4f} | {'ok' if eq else 'FAIL'} |")
    md.append("")
if tests:
    md += ["## Tests", "", f"{tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} skipped", ""]
    for k, v in tests.get("suites", {}).items():
        md.append(f"- {k}: {v['summary']}")
open(f"{R}/REPORT.md", "w").write("\n".join(md) + "\n")
print("wrote", f"{R}/REPORT.md")
