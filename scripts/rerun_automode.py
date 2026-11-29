"""Re-run only the auto-mode selection for an existing calibration file (no recalibration)."""
import argparse, json, time
from mcfg.automode import select_mode
from mcfg.calibration import apply_calibration, load_calibration, save_calibration
from mcfg.data import calibration_prompts
from mcfg.loading import default_gate_config, load_model, model_type_of
from mcfg.spec import resolve_adapter
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("calibration")
ap.add_argument("--hold-n", type=int, default=6); ap.add_argument("--hold-len", type=int, default=128)
a = ap.parse_args(); t0 = time.time()
model, tok = load_model(a.model); ad = resolve_adapter(model)
cal = load_calibration(a.calibration); apply_calibration(ad, cal)
cfg = default_gate_config(model_type_of(model), a.model)
rep = select_mode(ad, cal, calibration_prompts(tok, n=a.hold_n, max_len=a.hold_len, offset=7), cfg, batch_sizes=(1, 8), new_tokens=16)
cal.info["automode"] = rep
save_calibration(cal, a.calibration)
print(f"[{time.time()-t0:.0f}s] auto mode choice: {rep['choice']}")
for r in rep["results"]:
    print(f"  {r['mode']:7s} kv={r.get('kv_policy','-'):4s} chunk={r.get('chunk',1)} mid={r.get('use_mid','-')} s0={r.get('use_stage0','-')} th={r.get('thresholds','-'):12s} ppl x{r['ppl_ratio']:.4f} passes={r['avg_passes']:.2f} ms/tok={ {b: round(v,1) for b,v in r['ms_per_token'].items()} }", flush=True)
