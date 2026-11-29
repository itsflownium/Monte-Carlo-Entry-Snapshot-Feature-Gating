"""GPTQ support: quantization (Frantar et al., 2022), standard int4 packing, a QuantLinear that the
adapters can use unchanged, exact permutation of *already packed* GPTQ weights, and
``ash export --format gptq`` (permute first, then quantize).

Layout (AutoGPTQ convention, W = [out, in]):
  qweight [in/8, out] int32   -- 8 x 4-bit codes packed along the input dim
  qzeros  [G, out/8] int32    -- zero points packed along the output dim
  scales  [G, out]   fp16
  g_idx   [in]       int32    -- group of each input column
  W[o, i] = scales[g_idx[i], o] * (code[i, o] - zero[g_idx[i], o])

Permuting MLP hidden units:
* gate/up (units = output columns): permute columns of qweight / scales and of the unpacked zeros.
  Exact.
* down (units = input rows): unpack qweight rows, permute, repack, and permute g_idx the same way
  (act-order style indexing). Exact in integer space.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

BITS = 4
PACK = 32 // BITS


# ------------------------------------------------------------------------------------------- packing
def pack_rows(codes: torch.Tensor) -> torch.Tensor:
    """codes [R, C] int (0..15), R % 8 == 0 -> int32 [R/8, C] (packed along rows)."""
    R, C = codes.shape
    c = codes.to(torch.int64).view(R // PACK, PACK, C)
    out = torch.zeros(R // PACK, C, dtype=torch.int64, device=codes.device)
    for j in range(PACK):
        out |= (c[:, j] & 0xF) << (BITS * j)
    return out.to(torch.int32)


def unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    P, C = packed.shape
    p = packed.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(p >> (BITS * j)) & 0xF for j in range(PACK)], 1).reshape(P * PACK, C).to(torch.int32)


def pack_cols(codes: torch.Tensor) -> torch.Tensor:
    return pack_rows(codes.t().contiguous()).t().contiguous()


def unpack_cols(packed: torch.Tensor) -> torch.Tensor:
    return unpack_rows(packed.t().contiguous()).t().contiguous()


def dequantize(qweight, qzeros, scales, g_idx) -> torch.Tensor:
    """-> W [out, in] in scales.dtype."""
    codes = unpack_rows(qweight)                 # [in, out]
    zeros = unpack_cols(qzeros)                  # [G, out]
    g = g_idx.long()
    W = (codes.to(torch.float32) - zeros[g].to(torch.float32)) * scales[g].to(torch.float32)
    return W.t().contiguous().to(scales.dtype)


# ------------------------------------------------------------------------------------------- GPTQ
@torch.no_grad()
def gptq_quantize(W: torch.Tensor, H: torch.Tensor, group: int = 128, damp: float = 0.01, block: int = 128):
    """GPTQ with asymmetric per-(row, group) min/max grids. W [out, in], H [in, in] (sum of x x^T).
    Returns codes [out, in] (0..15), scales [G, out], zeros [G, out] (both fp32), g_idx [in]."""
    W = W.clone().float()
    out_f, in_f = W.shape
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(in_f, device=H.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    maxq = 2 ** BITS - 1
    G = math.ceil(in_f / group)
    scales = torch.zeros(G, out_f, device=W.device)
    zeros = torch.zeros(G, out_f, device=W.device)
    codes = torch.zeros(out_f, in_f, dtype=torch.int32, device=W.device)

    def grid(cols):
        xmin = torch.minimum(cols.min(1).values, torch.zeros(out_f, device=W.device))
        xmax = torch.maximum(cols.max(1).values, torch.zeros(out_f, device=W.device))
        same = (xmin == xmax)
        xmin[same], xmax[same] = -1, 1
        s = (xmax - xmin) / maxq
        z = torch.round(-xmin / s)
        return s, z

    for i1 in range(0, in_f, block):
        i2 = min(i1 + block, in_f)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s, z = grid(torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :group])
                scales[col // group], zeros[col // group] = s, z
            s, z = scales[col // group], zeros[col // group]
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s) + z, 0, maxq)
            codes[:, col] = q.to(torch.int32)
            qd = s * (q - z)
            err = (w - qd) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    g_idx = torch.arange(in_f, device=W.device, dtype=torch.int32) // group
    return codes, scales, zeros, g_idx


def pack_gptq(codes, scales, zeros, g_idx, dtype=torch.float16):
    return dict(qweight=pack_rows(codes.t().contiguous()), qzeros=pack_cols(zeros.to(torch.int32)),
                scales=scales.to(dtype), g_idx=g_idx.to(torch.int32))


# ------------------------------------------------------------------------------------------- module
class QuantLinear(nn.Module):
    """4-bit GPTQ linear. ``.weight`` dequantizes on access (so adapters that read weights directly keep
    working); memory holds only the packed int4 weights + scales."""

    def __init__(self, in_features, out_features, bias=False, group=128, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        self.in_features, self.out_features, self.group, self.dtype_ = in_features, out_features, group, dtype
        G = math.ceil(in_features / group)
        self.register_buffer("qweight", torch.zeros(in_features // PACK, out_features, dtype=torch.int32, device=device))
        self.register_buffer("qzeros", torch.zeros(G, out_features // PACK, dtype=torch.int32, device=device))
        self.register_buffer("scales", torch.zeros(G, out_features, dtype=torch.float16, device=device))
        self.register_buffer("g_idx", (torch.arange(in_features, device=device) // group).to(torch.int32))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device)) if bias else None

    @property
    def weight(self):
        from ash.kernels.gptq_dequant import available, dequantize_fast
        if available(self.qweight):  # one Triton pass, bit-identical to the reference path below
            return dequantize_fast(self.qweight, self.qzeros, self.scales, self.g_idx, self.dtype_)
        return dequantize(self.qweight, self.qzeros, self.scales, self.g_idx).to(self.dtype_)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype), self.bias)

    # -- exact permutations of the hidden-unit axis on packed data
    @torch.no_grad()
    def permute_out_(self, perm: torch.Tensor):
        """Reorder output features (gate/up rows of W)."""
        perm = perm.to(self.qweight.device).long()
        self.qweight.copy_(self.qweight.index_select(1, perm))
        self.scales.copy_(self.scales.index_select(1, perm))
        self.qzeros.copy_(pack_cols(unpack_cols(self.qzeros).index_select(1, perm)))
        if self.bias is not None:
            self.bias.copy_(self.bias.index_select(0, perm))

    @torch.no_grad()
    def permute_in_(self, perm: torch.Tensor):
        """Reorder input features (down columns of W): unpack -> permute -> repack, g_idx follows."""
        perm = perm.to(self.qweight.device).long()
        codes = unpack_rows(self.qweight).index_select(0, perm)
        self.qweight.copy_(pack_rows(codes))
        self.g_idx.copy_(self.g_idx.index_select(0, perm))


@torch.no_grad()
def quantize_linear(lin: nn.Linear, H: torch.Tensor, group=128) -> QuantLinear:
    W = lin.weight.data
    codes, scales, zeros, g_idx = gptq_quantize(W, H, group=group)
    q = QuantLinear(W.shape[1], W.shape[0], bias=lin.bias is not None, group=group, dtype=W.dtype, device=W.device)
    p = pack_gptq(codes, scales, zeros, g_idx)
    for k, v in p.items():
        getattr(q, k).copy_(v)
    if lin.bias is not None:
        q.bias.data.copy_(lin.bias.data)
    return q


# ------------------------------------------------------------------------------------------- whole model
def _target_linears(model):
    """nn.Linear modules inside the transformer blocks (embeddings / LM head / tiny gates excluded)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.in_features % 32 == 0 and mod.out_features % PACK == 0 \
                and "lm_head" not in name and "embed" not in name and "exit_gate" not in name \
                and min(mod.in_features, mod.out_features) >= 64:
            out[name] = mod
    return out


@torch.no_grad()
def collect_hessians(model, forward_fn, prompts, names):
    """Accumulate H = 2/N * sum x x^T of the inputs to each named Linear. Inputs are captured at the
    F.linear level (keyed by the weight tensor), so adapters that call F.linear on module weights directly
    (instead of calling the module) are covered too."""
    mods = dict(model.named_modules())
    by_ptr = {mods[n].weight.data_ptr(): n for n in names}
    H: Dict[str, torch.Tensor] = {}
    n: Dict[str, int] = {}
    orig = F.linear

    def linear(x, w, b=None):
        name = by_ptr.get(w.data_ptr())
        if name is not None and w.shape != mods[name].weight.shape:
            name = None  # a slice/view sharing the storage pointer, not the module's weight
        if name is not None:
            xf = x.detach().reshape(-1, x.shape[-1]).float()
            if name not in H:
                H[name] = torch.zeros(xf.shape[1], xf.shape[1], device=xf.device)
                n[name] = 0
            H[name] += 2 * xf.t() @ xf
            n[name] += xf.shape[0]
        return orig(x, w, b)

    F.linear = linear
    torch.nn.functional.linear = linear
    try:
        for ids in prompts:
            forward_fn(ids)
    finally:
        F.linear = orig
        torch.nn.functional.linear = orig
    missing = [k for k in names if k not in H]
    if missing:
        raise RuntimeError(f"no inputs captured for {missing[:3]} (module never used in the forward)")
    return {k: H[k] / max(1, n[k]) for k in H}


@torch.no_grad()
def quantize_model(model, forward_fn, prompts, group=128, say=print, max_hessian_gb=24.0):
    """GPTQ-quantize every target Linear in place (replaced by QuantLinear). Hessians are collected in
    memory-bounded groups of modules."""
    targets = _target_linears(model)
    names = list(targets)
    i = 0
    while i < len(names):
        batch, gb = [], 0.0
        while i < len(names) and (not batch or gb + targets[names[i]].in_features ** 2 * 4 / 1e9 <= max_hessian_gb):
            gb += targets[names[i]].in_features ** 2 * 4 / 1e9
            batch.append(names[i]); i += 1
        say(f"  GPTQ: collecting Hessians for {len(batch)} layers ({gb:.1f} GB)")
        Hs = collect_hessians(model, forward_fn, prompts, batch)
        for name in batch:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            q = quantize_linear(getattr(parent, attr), Hs[name], group=group)
            setattr(parent, attr, q)
            del Hs[name]
        torch.cuda.empty_cache()
    return list(targets)


def export_gptq(model_name, output, calibration=None, bits=4, say=print, n_prompts=8, prompt_len=256):
    from safetensors.torch import save_file
    from ..calibration import apply_calibration, load_calibration, save_calibration
    from ..cli import bundled_calibration
    from ..data import calibration_prompts
    from ..errors import ASHError
    from ..loading import load_model, model_type_of
    from ..spec import resolve_adapter
    if bits != 4:
        raise ASHError("GUARDRAIL", "only 4-bit GPTQ is supported", "use --bits 4")
    model, tok = load_model(model_name)
    mt = model_type_of(model)
    if mt == "inkling2_loop":
        raise ASHError("GUARDRAIL", "inkling2_loop models (TML varloop, Inkling 2 Mini) already ship NVFP4/MXFP8 expert weights (stacked expert tensors, not "
                        "Linear layers); GPTQ re-quantization is not supported for them", "use the original checkpoint")
    ad = resolve_adapter(model)
    cal_path = calibration or bundled_calibration(model_name)
    cal = load_calibration(cal_path) if cal_path else None
    if cal is not None:
        say("  permuting MLP units with the calibration's order (before quantizing)")
        apply_calibration(ad, cal)
    prompts = calibration_prompts(tok, n=n_prompts, max_len=prompt_len)
    P = ad.default_passes
    names = quantize_model(model, lambda ids: ad.reference_forward(ids, P), prompts, say=say)
    os.makedirs(output, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(output, "model.safetensors"))
    model.config.save_pretrained(output)
    tok.save_pretrained(output)
    with open(os.path.join(output, "quantize_config.json"), "w") as f:
        json.dump({"bits": 4, "group_size": 128, "desc_act": False, "sym": False, "format": "gptq",
                   "quantized_modules": names, "source_model": model_name, "ash_permuted": cal is not None}, f, indent=1)
    if cal is not None:
        cal.info["permutations_applied"] = True
        save_calibration(cal, os.path.join(output, "ash_calibration.json"))
    say(f"  wrote {output}")
    return output


def load_gptq(path, device="cuda", dtype=torch.bfloat16):
    """Load an ASH GPTQ export: modules listed in quantize_config.json become QuantLinear."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    qc = json.load(open(os.path.join(path, "quantize_config.json")))
    src = qc["source_model"]
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if getattr(cfg, "auto_map", None):
        cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=dtype)
    for name in qc["quantized_modules"]:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        lin = getattr(parent, attr)
        setattr(parent, attr, QuantLinear(lin.in_features, lin.out_features, bias=lin.bias is not None,
                                          group=qc["group_size"], dtype=dtype, device=device))
    sd = load_file(os.path.join(path, "model.safetensors"), device=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("inv_freq")]
    if missing or unexpected:
        raise RuntimeError(f"GPTQ load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.to(device).eval()
    return model, AutoTokenizer.from_pretrained(path, trust_remote_code=True)
