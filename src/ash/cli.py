"""``ash`` command line: doctor | init | inspect | calibrate | serve | export | mcp.

Every command accepts ``--json`` (one machine-readable JSON object on stdout) and ``--yes`` (never
prompt). Guardrails for unattended (agent) use: nothing downloads large weights without
``--allow-download``, the server binds 127.0.0.1 unless ``--host`` is given explicitly, and long
calibration only runs via ``ash calibrate`` or ``ash init --calibrate``. Errors are reported with a
stable code (see ash.errors) and a hint.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Optional

from .errors import ASHError

SUPPORTED = {
    "inkling2_loop": ("thinkingmachines/TML-d24-varloop-research, thinkingmachines/Inkling-2-Mini", ">=5.24"),
    "ouro": ("ByteDance/Ouro-1.4B-Thinking, ByteDance/Ouro-2.6B-Thinking", "<4.56"),
    "huginn_raven": ("tomg-group-umd/huginn-0125", "<4.56"),
}


# ------------------------------------------------------------------------------------------- output
class Out:
    def __init__(self, as_json: bool):
        self.json = as_json
        self.data: dict = {}

    def say(self, msg: str):
        if not self.json:
            print(msg, flush=True)

    def done(self, ok: bool = True, **data):
        self.data.update(data)
        self.data["ok"] = ok
        if self.json:
            print(json.dumps(self.data, default=str))
        return 0 if ok else 1

    def error(self, err: ASHError):
        if self.json:
            print(json.dumps({"ok": False, **err.to_dict()}))
        else:
            print(f"error [{err.code}]: {err.detail}\n  hint: {err.hint}", file=sys.stderr)
        return 2


def _confirm(args, question: str) -> bool:
    if args.yes or args.json:
        return False
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


# ------------------------------------------------------------------------------------------- helpers
def bundled_calibration(model_name: str) -> Optional[str]:
    base = os.path.join(os.path.dirname(__file__), "calibrations")
    path = os.path.join(base, model_name.rstrip("/").split("/")[-1] + ".json")
    return path if os.path.exists(path) else None


def is_cached(model_name: str) -> bool:
    if os.path.isdir(model_name):
        return True
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def _require_download(args, model_name):
    if is_cached(model_name):
        return
    if args.allow_download or _confirm(args, f"{model_name} is not downloaded yet. Download it now?"):
        return
    raise ASHError("GUARDRAIL", f"{model_name} is not in the local cache",
                    "re-run with --allow-download (downloads the model weights from the Hugging Face Hub)")


# ------------------------------------------------------------------------------------------- commands
def cmd_doctor(args, out: Out):
    checks = []

    def add(name, ok, detail="", code=None, hint=""):
        checks.append({"check": name, "ok": ok, "detail": detail, **({"error": code, "hint": hint} if not ok and code else {})})
        out.say(f"  [{'ok' if ok else '!!'}] {name}: {detail}" + (f"  -> {hint}" if not ok and hint else ""))

    out.say("ash doctor")
    add("python", sys.version_info >= (3, 10), sys.version.split()[0])
    try:
        import torch
        add("torch", True, torch.__version__)
        cuda = torch.cuda.is_available()
        add("cuda gpu", cuda, torch.cuda.get_device_name(0) if cuda else "none", "NO_GPU",
            "ASH runs looped models on a CUDA GPU")
        if cuda:
            free, total = torch.cuda.mem_get_info()
            add("gpu memory", True, f"{total / 1e9:.0f} GB total, {free / 1e9:.0f} GB free")
            add("cuda runtime", True, str(torch.version.cuda))
    except Exception as e:
        add("torch", False, str(e), "NO_GPU", "install a CUDA build of PyTorch")
    try:
        import triton
        add("triton", True, triton.__version__)
    except Exception:
        add("triton", False, "not installed (fused kernels fall back to PyTorch)")
    try:
        import transformers
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        v = Version(transformers.__version__)
        fams = [f"{fam} ({'ok' if SpecifierSet(spec).contains(v) else 'needs transformers' + spec})"
                for fam, (_, spec) in SUPPORTED.items()]
        add("transformers", True, f"{transformers.__version__}; " + ", ".join(fams))
    except Exception:
        add("transformers", False, "not installed", "TRANSFORMERS_VERSION", "pip install 'ash[hf]'")
    du = shutil.disk_usage(os.path.expanduser("~"))
    add("disk", du.free > 60e9, f"{du.free / 1e9:.0f} GB free", "GUARDRAIL" if du.free <= 60e9 else None,
        "the supported checkpoints need up to ~60 GB")
    try:
        from huggingface_hub import get_token
        add("huggingface login", True, "token present" if get_token() else "not logged in (public models still work)")
    except Exception:
        pass
    ok = all(c["ok"] for c in checks if c["check"] in ("python", "torch", "cuda gpu"))
    return out.done(ok, checks=checks)


def _load_and_wrap(args, out: Out, verify=True):
    from .api import verify_equivalence
    from .loading import load_model, model_type_of
    from .spec import resolve_adapter
    _require_download(args, args.model)
    out.say(f"loading {args.model} ...")
    model, tok = load_model(args.model)
    mt = model_type_of(model)
    ad = resolve_adapter(model)
    rep = None
    if verify:
        out.say("checking the wrapper reproduces the model's own forward (equivalence check) ...")
        from .loading import default_gate_config
        P = default_gate_config(mt, args.model).max_passes
        rep = verify_equivalence(ad, passes=(1, min(P, 4)), T=12, vocab=min(30000, getattr(tok, "vocab_size", 30000)))
    return model, tok, mt, ad, rep


def cmd_inspect(args, out: Out):
    from .loading import default_gate_config
    model, tok, mt, ad, rep = _load_and_wrap(args, out, verify=not args.no_verify)
    cfg = default_gate_config(mt, args.model)
    cal = bundled_calibration(args.model)
    info = {
        "model": args.model, "family": mt, "adapter": type(ad).__name__, "core_layers": ad.n_core,
        "default_passes": ad.default_passes, "gate_passes": [cfg.min_passes, cfg.max_passes],
        "activation": ad.activation_kind, "moe": ad.is_moe, "snapshot": "mlp-prefix" if ad.split_mlp else "whole-layer",
        "cuda_graphs": bool(getattr(ad, "graph_safe", False)), "supported_transformers": ad.supported_transformers,
        "equivalence": rep, "bundled_calibration": cal,
    }
    if cal:
        from .calibration import load_calibration
        c = load_calibration(cal)
        info["automode_choice"] = (c.info.get("automode") or {}).get("choice")
        info["calibrated_score"] = c.score
    for k, v in info.items():
        out.say(f"  {k}: {v}")
    return out.done(True, **info)


def cmd_calibrate(args, out: Out):
    from .automode import select_mode
    from .calibration import Calibrator, save_calibration
    from .data import calibration_prompts
    from .loading import default_gate_config
    model, tok, mt, ad, rep = _load_and_wrap(args, out)
    cfg = default_gate_config(mt, args.model)
    out.say(f"calibrating on {args.n} held-out prompts ({args.len} tokens each) ...")
    cal = Calibrator(ad, cfg, n_min=args.n_min).run(calibration_prompts(tok, n=args.n, max_len=args.len))
    cal.info.update(model=args.model, equivalence=rep)
    out.say("choosing the fastest mode that keeps quality ('never worse' auto mode) ...")
    cal.info["automode"] = select_mode(ad, cal, calibration_prompts(tok, n=6, max_len=128, offset=7), cfg,
                                       batch_sizes=(1, 8), new_tokens=16)
    path = args.out or (args.model.rstrip("/").split("/")[-1] + ".json")
    save_calibration(cal, path)
    out.say(f"saved {path}; auto mode: {cal.info['automode']['choice']}")
    return out.done(True, path=path, score=cal.score, sim=cal.info["sim"], automode=cal.info["automode"]["choice"])


def cmd_init(args, out: Out):
    import yaml
    from .loading import default_gate_config
    out.say("1/4 environment")
    d = Out(True)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        cmd_doctor(args, d)
    if not d.data.get("ok"):
        raise ASHError("NO_GPU", "environment check failed", "run `ash doctor` for details")
    out.say("2/4 model + equivalence check")
    model, tok, mt, ad, rep = _load_and_wrap(args, out)
    out.say("3/4 calibration")
    cal = bundled_calibration(args.model)
    if cal is None:
        if args.calibrate or _confirm(args, "No bundled calibration for this model. Calibrate now (takes minutes of GPU time)?"):
            args.out = args.calibration_out or (args.model.rstrip("/").split("/")[-1] + ".json")
            sub = Out(True)
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                cmd_calibrate(args, sub)
            cal = args.out
        else:
            raise ASHError("CALIBRATION_MISSING", f"no calibration for {args.model}",
                            "re-run with --calibrate, or run `ash calibrate MODEL`")
    out.say("4/4 writing ash.yaml")
    cfg = default_gate_config(mt, args.model, preset=args.preset)
    conf = {"model": args.model, "family": mt, "calibration": os.path.abspath(cal), "preset": args.preset,
            "mode": "auto", "gate": {k: getattr(cfg, k) for k in ("min_passes", "max_passes", "kv_policy", "cuda_graphs")},
            "server": {"host": "127.0.0.1", "port": 8000}, "equivalence": rep}
    with open(args.config, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(conf, default=str)), f, sort_keys=False)
    out.say(f"wrote {args.config}. Start the server with:  ash serve --config {args.config}")
    return out.done(True, config=os.path.abspath(args.config), calibration=os.path.abspath(cal))


def cmd_serve(args, out: Out):
    import yaml
    from .calibration import load_calibration
    from .loading import default_gate_config
    from .server import serve
    from .wrapper import ASHGenerator
    conf = {}
    if args.config:
        with open(args.config) as f:
            conf = yaml.safe_load(f)
        args.model = args.model or conf["model"]
    if not args.model:
        raise ASHError("AUTODETECT_FAILED", "no model given", "pass MODEL or --config ash.yaml")
    host = args.host or conf.get("server", {}).get("host", "127.0.0.1")
    port = args.port or conf.get("server", {}).get("port", 8000)
    model, tok, mt, ad, _ = _load_and_wrap(args, out, verify=not args.no_verify)
    cal_path = args.calibration or conf.get("calibration") or bundled_calibration(args.model)
    cal = None
    if cal_path:
        from .calibration import apply_calibration
        cal = load_calibration(cal_path)
        apply_calibration(ad, cal)
    cfg = default_gate_config(mt, args.model, preset=args.preset or conf.get("preset", "balanced"))
    if cal is None:
        cfg.mode = "off"
        out.say("no calibration: serving at fixed depth (mode=off)")
    gen = ASHGenerator(ad, cfg, cal)
    out.say(f"serving {args.model} on http://{host}:{port}/v1 (OpenAI-compatible)")
    serve(gen, tok, args.model, host=host, port=port, automode=(cal.info.get("automode") if cal else None))
    return 0


def cmd_export(args, out: Out):
    from .quant import export_model
    _require_download(args, args.model)
    path = export_model(args.model, args.format, args.output, calibration=args.calibration, bits=args.bits,
                        say=out.say)
    return out.done(True, path=path, format=args.format)


def cmd_mcp(args, out: Out):
    from .mcp_server import run_stdio
    run_stdio()
    return 0


# ------------------------------------------------------------------------------------------- entry
def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable JSON output")
    common.add_argument("--yes", "-y", action="store_true", help="never prompt (unattended / agent use)")
    common.add_argument("--allow-download", action="store_true", help="allow downloading model weights")
    p = argparse.ArgumentParser(prog="ash", description=__doc__.splitlines()[0], parents=[common])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", parents=[common], help="check GPU, CUDA, PyTorch, transformers, disk, HF login")
    s = sub.add_parser("inspect", parents=[common], help="detect the model layout and verify equivalence")
    s.add_argument("model"); s.add_argument("--no-verify", action="store_true")
    s = sub.add_parser("calibrate", parents=[common], help="calibrate thresholds + auto mode (GPU minutes)")
    s.add_argument("model"); s.add_argument("--n", type=int, default=36); s.add_argument("--len", type=int, default=384)
    s.add_argument("--n-min", type=int, default=2000); s.add_argument("--out")
    s = sub.add_parser("init", parents=[common], help="guided setup -> ash.yaml")
    s.add_argument("model"); s.add_argument("--preset", default="balanced", choices=["conservative", "balanced", "fast"])
    s.add_argument("--calibrate", action="store_true", help="calibrate if no bundled calibration exists")
    s.add_argument("--config", default="ash.yaml"); s.add_argument("--calibration-out")
    s.add_argument("--n", type=int, default=36); s.add_argument("--len", type=int, default=384)
    s.add_argument("--n-min", type=int, default=2000)
    s = sub.add_parser("serve", parents=[common], help="OpenAI-compatible server")
    s.add_argument("model", nargs="?"); s.add_argument("--config"); s.add_argument("--calibration")
    s.add_argument("--host", default=None, help="bind address (default 127.0.0.1; set explicitly to expose)")
    s.add_argument("--port", type=int, default=None); s.add_argument("--preset", default=None)
    s.add_argument("--no-verify", action="store_true")
    s = sub.add_parser("export", parents=[common], help="permute-then-quantize export (gptq | gguf)")
    s.add_argument("model"); s.add_argument("--format", choices=["gptq", "gguf"], required=True)
    s.add_argument("--output", required=True); s.add_argument("--calibration"); s.add_argument("--bits", type=int, default=4)
    sub.add_parser("mcp", parents=[common], help="MCP server over stdio (tools for agents)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = Out(getattr(args, "json", False))
    fn = {"doctor": cmd_doctor, "inspect": cmd_inspect, "calibrate": cmd_calibrate, "init": cmd_init,
          "serve": cmd_serve, "export": cmd_export, "mcp": cmd_mcp}[args.cmd]
    try:
        return fn(args, out)
    except ASHError as e:
        return out.error(e)


if __name__ == "__main__":
    sys.exit(main())
