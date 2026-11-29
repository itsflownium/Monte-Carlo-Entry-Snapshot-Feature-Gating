"""Public entry point: ``mcfg.wrap(model) -> MCFGGenerator``."""
from __future__ import annotations

from typing import Optional, Union

import torch

from .adapters.base import LoopedAdapter
from .calibration import apply_calibration, load_calibration
from .config import GateConfig
from .errors import MCFGError
from .spec import LoopSpec, resolve_adapter
from .wrapper import Calibration, MCFGGenerator, Telemetry


@torch.no_grad()
def teacher_forced_logits(gen: MCFGGenerator, ids: torch.Tensor, prefix: int = 1) -> torch.Tensor:
    """Run ids through the wrapper's own decode loop (prefill ``prefix`` tokens at full depth, then one
    token per step) and return logits for positions prefix-1 .. T-1: [B, T-prefix+1, V]."""
    base = gen.adapter
    B, T = ids.shape
    gen._use_graph_adapter(B, ids.device)
    try:
        return _teacher_forced(gen, ids, prefix)
    finally:
        gen.adapter = base


def _teacher_forced(gen, ids, prefix):
    ad, cfg = gen.adapter, gen.config
    B, T = ids.shape
    from .kv_carry import kv_storage
    with kv_storage(cfg.kv_storage):
        cache = ad.new_cache(B, T + 1, cfg.max_passes)
    pre = ad.prelude(ids[:, :prefix], 0, cache, None)
    h = None
    for p in range(cfg.max_passes):
        x = ad.pass_input(pre, h, p)
        for i in range(ad.n_core):
            x, _ = ad.core_layer(i, x, p, 0, cache, None)
        h = x
    out = [ad.coda(h, pre, 0, cache, None)[:, -1]]
    tel = Telemetry()
    rd = torch.full((B,), cfg.max_passes, device=ids.device)
    for t in range(prefix, T):
        lg, rd = gen._decode_step(ids[:, t:t + 1], t, cache, tel, True, rd)
        out.append(lg)
    return torch.stack(out, 1), tel


@torch.no_grad()
def verify_equivalence(adapter: LoopedAdapter, passes=(1, 2), T: int = 12, vocab: Optional[int] = None,
                       seed: int = 0) -> dict:
    """Fixed-depth wrapper vs the model's own forward. fp32: max abs diff; low precision: greedy
    agreement + max relative logit diff."""
    dev = getattr(adapter, "device", "cuda")
    vocab = vocab or 256
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, vocab, (1, T), generator=g).to(dev)
    report = {}
    low_prec = getattr(adapter, "dtype", torch.float32) in (torch.bfloat16, torch.float16)
    for P in passes:
        gen = MCFGGenerator(adapter, GateConfig(mode="off", max_passes=P))
        got, _ = teacher_forced_logits(gen, ids, prefix=1)
        ref = adapter.reference_forward(ids, P)
        got, ref = got.float(), ref.float()
        diff = (got - ref).abs().max().item()
        scale = ref.abs().max().item() + 1e-6
        agree_mask = got.argmax(-1) == ref.argmax(-1)
        agree = agree_mask.float().mean().item()
        top2 = ref.topk(2, dim=-1).values
        confident = (top2[..., 0] - top2[..., 1]) > 2 * diff  # argmax cannot flip here unless something is wrong
        conf_agree = agree_mask[confident].float().mean().item() if bool(confident.any()) else 1.0
        floor = None
        if low_prec and hasattr(adapter, "reference_decode"):
            # the model's own incremental decode vs its own full forward = its bf16 noise floor
            floor = (adapter.reference_decode(ids, P).float() - ref).abs().max().item()
        if low_prec and floor is not None:
            ok = diff <= 1.5 * floor + 1e-3 * scale and conf_agree == 1.0
        elif low_prec:
            ok = diff / scale < 5e-2 and conf_agree == 1.0
        else:
            ok = diff / scale < 1e-4 and agree == 1.0
        report[P] = dict(max_abs_diff=diff, rel=diff / scale, greedy_agreement=agree,
                         confident_agreement=conf_agree, noise_floor=floor, ok=ok)
        if not ok:
            raise MCFGError("EQUIVALENCE_MISMATCH",
                            f"passes={P}: max |logit diff|={diff:.4g} (rel {diff / scale:.3g}), greedy agreement {agree:.3f}")
    return report


def wrap(model, spec: Optional[LoopSpec] = None, config: Optional[GateConfig] = None,
         calibration: Union[None, str, Calibration] = None, verify: bool = True,
         verify_passes=(1, 2)) -> MCFGGenerator:
    """Wrap a looped model. ``calibration`` may be a path, a Calibration, or None (gating then needs
    explicit thresholds, or use ``mode='off'``)."""
    adapter = resolve_adapter(model, spec)
    if verify:
        vocab = getattr(getattr(model, "config", None), "vocab_size", None) or getattr(getattr(model, "cfg", None), "vocab", None)
        adapter.verify_report = verify_equivalence(adapter, verify_passes, vocab=vocab)
    cal = None
    if isinstance(calibration, str):
        cal = load_calibration(calibration)
    elif isinstance(calibration, Calibration):
        cal = calibration
    if cal is not None and cal.permutations:
        apply_calibration(adapter, cal)
    return MCFGGenerator(adapter, config or GateConfig(max_passes=adapter.default_passes), cal)
