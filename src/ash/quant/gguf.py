"""GGUF support: permute-then-quantize export and a dequantizing loader.

llama.cpp cannot run these looped architectures (no graph support for their loops), so GGUF here is a
storage / interchange format: the loader dequantizes into a normal PyTorch model that ASH wraps.
* Export writes Q8_0 (default) or Q4_0 blocks (32 values along the input dim of each weight row) for
  2-D weights, F16 for the rest, with the ASH calibration embedded. Permutation happens *before*
  quantization, so the stored model is exactly the quantization of the permuted model.
* Loading dequantizes any type the ``gguf`` package can read (incl. third-party K-quants).
* Permuting an already quantized GGUF weight: reordering gate/up *rows* moves whole blocks (exact);
  reordering down *columns* breaks blocks, so it needs dequantize -> permute -> requantize (lossy,
  measured by ``requantize_permute_error``).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

QTYPES = {"Q8_0", "Q4_0"}


def _gguf():
    import gguf
    return gguf


def _short(name: str) -> str:
    return name if len(name) < 64 else "h_" + hashlib.sha1(name.encode()).hexdigest()[:40]


def export_gguf(model_name, output, calibration=None, qtype="Q8_0", say=print):
    from ..calibration import apply_calibration, load_calibration
    from ..cli import bundled_calibration
    from ..loading import load_model, model_type_of
    from ..spec import resolve_adapter
    gguf = _gguf()
    T = gguf.GGMLQuantizationType
    qt = getattr(T, qtype)
    model, tok = load_model(model_name)
    mt = model_type_of(model)
    if mt == "inkling2_loop":
        from ..errors import ASHError
        raise ASHError("GUARDRAIL", "inkling2_loop models (TML varloop, Inkling 2 Mini) already ship NVFP4/MXFP8 expert "
                        "weights; re-quantizing them to GGUF would stack a second 4-bit error (and Q8_0 would be "
                        "larger than the original)", "use the original checkpoint")
    ad = resolve_adapter(model)
    cal_path = calibration or bundled_calibration(model_name)
    cal = load_calibration(cal_path) if cal_path else None
    if cal is not None:
        say("  permuting MLP units with the calibration's order (before quantizing)")
        apply_calibration(ad, cal)
    meta = {"ash.source_model": model_name, "ash.model_type": mt,
            "ash.config": json.dumps(model.config.to_dict(), default=str)}
    if cal is not None:
        from dataclasses import asdict
        d = asdict(cal)
        d["info"] = dict(d["info"], permutations_applied=True)
        meta["ash.calibration"] = json.dumps(d, default=str)
    output, n_q = write_gguf(model.state_dict(), output, meta, qtype)
    say(f"  wrote {output} ({n_q} tensors as {qtype})")
    return output


def write_gguf(state_dict, output, meta: dict, qtype="Q8_0"):
    """Write a state dict: 2-D+ weights with input dim % 32 == 0 as ``qtype`` blocks, the rest F16."""
    gguf = _gguf()
    qt = getattr(gguf.GGMLQuantizationType, qtype)
    if not output.endswith(".gguf"):
        output = output + ".gguf"
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    w = gguf.GGUFWriter(output, arch="ash")
    for k, v in meta.items():
        w.add_string(k, v)
    names, n_q = {}, 0
    for name, t in state_dict.items():
        arr = t.detach().float().cpu().numpy()
        short = _short(name)
        names[short] = name
        if arr.ndim >= 2 and arr.shape[-1] % 32 == 0 and arr.size >= 4096 and "embed" not in name and "wte" not in name:
            w.add_tensor(short, gguf.quants.quantize(arr, qt), raw_dtype=qt)
            n_q += 1
        else:
            w.add_tensor(short, arr.astype(np.float16))
    w.add_string("ash.names", json.dumps(names))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return output, n_q


def read_gguf(path):
    """-> (metadata dict, {hf_name: float32 numpy array})."""
    gguf = _gguf()
    r = gguf.GGUFReader(path)
    meta = {}
    for k, f in r.fields.items():
        if k.startswith(("ash.", "mcfg.")):  # "mcfg." = files exported before the rename to ASH
            meta["ash." + k.split(".", 1)[1]] = bytes(f.parts[f.data[0]]).decode()
    names = json.loads(meta.get("ash.names", "{}"))
    tensors = {}
    for t in r.tensors:
        data = gguf.quants.dequantize(t.data, t.tensor_type)
        shape = tuple(int(x) for x in reversed(t.shape))  # GGUF stores dims innermost-first
        tensors[names.get(t.name, t.name)] = np.asarray(data, dtype=np.float32).reshape(shape)
    return meta, tensors


def load_gguf(path, device="cuda", dtype=torch.bfloat16):
    """Rebuild the model from an ASH GGUF file (weights dequantized to ``dtype``)."""
    from transformers import AutoConfig, AutoTokenizer
    meta, tensors = read_gguf(path)
    src = meta["ash.source_model"]
    mt = meta["ash.model_type"]
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    with torch.device(device):
        if mt == "inkling2_loop":
            from transformers import AutoModelForMultimodalLM
            model = AutoModelForMultimodalLM.from_config(cfg, dtype=dtype)
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=dtype)
    sd = {k: torch.from_numpy(v) for k, v in tensors.items()}
    own = model.state_dict()
    for k, v in sd.items():
        if k in own:
            own[k].copy_(v.to(own[k].dtype).view_as(own[k]))
    missing = [k for k in own if k not in sd and not k.endswith("inv_freq")]
    if missing:
        raise RuntimeError(f"GGUF load: missing tensors {missing[:5]}")
    cal = None
    if "ash.calibration" in meta:
        from ..wrapper import Calibration
        from ..calibration import upgrade_legacy_names
        d = upgrade_legacy_names(json.loads(meta["ash.calibration"]))
        for key in ("rms", "permutations", "snap_k"):
            d[key] = {int(k): v for k, v in d[key].items()}
        cal = Calibration(**d)
    return model.eval(), AutoTokenizer.from_pretrained(src, trust_remote_code=True), cal


def permute_rows_quantized(blocks: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Reorder rows of a block-quantized 2-D weight (whole rows move with their blocks): exact."""
    return blocks[perm]


def requantize_permute_error(arr: np.ndarray, perm: np.ndarray, qtype="Q8_0") -> float:
    """Max |error| from permuting *columns* of a quantized weight (dequantize -> permute -> requantize),
    relative to quantizing the permuted float weight directly."""
    gguf = _gguf()
    qt = getattr(gguf.GGMLQuantizationType, qtype)
    q = gguf.quants.quantize(arr, qt)
    back = gguf.quants.dequantize(q, qt)[:, perm]
    re = gguf.quants.dequantize(gguf.quants.quantize(np.ascontiguousarray(back), qt), qt)
    direct = gguf.quants.dequantize(gguf.quants.quantize(np.ascontiguousarray(arr[:, perm]), qt), qt)
    return float(np.abs(re - direct).max())
