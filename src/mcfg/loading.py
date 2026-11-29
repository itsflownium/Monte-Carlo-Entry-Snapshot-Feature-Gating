"""Load supported models and their default gate settings."""
from __future__ import annotations

from typing import Tuple

import torch

from .config import GateConfig

# Per-family defaults (verified properties): TML was post-trained at 3 passes -> gate passes 4-5 only.
FAMILY_DEFAULTS = {
    "inkling2_loop": dict(min_passes=3, max_passes=5, sample_frac=0.11),
    "ouro": dict(min_passes=1, max_passes=4, sample_frac=0.10),
    "huginn_raven": dict(min_passes=4, max_passes=32, sample_frac=0.10, patience=2, check_every=2),
    "toy": dict(min_passes=1, max_passes=4, sample_frac=0.25),
}


def default_gate_config(model_type: str, **overrides) -> GateConfig:
    kw = dict(FAMILY_DEFAULTS.get(model_type, {}))
    kw.update(overrides)
    return GateConfig(**kw)


def load_model(name: str, dtype=torch.bfloat16, device: str = "cuda") -> Tuple[torch.nn.Module, object]:
    """Load a supported looped model + tokenizer from the Hugging Face Hub (or a local path)."""
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    mt = getattr(cfg, "model_type", "")
    kw = dict(trust_remote_code=True)
    if mt == "inkling2_loop":
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(name, dtype=dtype, device_map=device)
    else:
        from transformers import AutoModelForCausalLM
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
        model = model.to(device)
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return model.eval(), tok


def model_type_of(model) -> str:
    from .adapters.toy import ToyLoopedTransformer
    if isinstance(model, ToyLoopedTransformer):
        return "toy"
    return getattr(getattr(model, "config", None), "model_type", "")
