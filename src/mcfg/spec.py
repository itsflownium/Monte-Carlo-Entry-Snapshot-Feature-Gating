"""LoopSpec, family registry and auto-detection.

Resolution order used by :func:`mcfg.wrap`:
1. built-in adapter for a recognised family (toy, Huginn, Ouro, TML varloop);
2. a user / agent supplied :class:`LoopSpec` (built into a :class:`GenericAdapter`);
3. otherwise a clear error: ``NOT_LOOPED`` for ordinary transformers, ``AUTODETECT_FAILED`` with the
   list of LoopSpec fields to fill in for looped models we do not recognise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from .adapters.base import LoopedAdapter, SnapAct, Snapshot
from .errors import MCFGError
from .kv_carry import PassKVCache

LOOP_STYLES = ("repeat_stack", "prelude_injected", "restart_with_messages", "custom")
# config keys that indicate a looped / recurrent-depth model
LOOP_CONFIG_KEYS = ("total_ut_steps", "mean_recurrence", "loop_config", "loop_num_passes",
                    "n_layers_in_recurrent_block", "num_passes", "recurrent_steps")


@dataclass
class LoopSpec:
    """Describes a looped model in terms of the adapter protocol.

    The callables receive our :class:`~mcfg.kv_carry.PassKVCache` through ``kv = (cache, slot, rows)``
    so that every (pass, layer) has its own cache slot.

    Required: ``embed_prelude``, ``core_layers``, ``coda_head``, ``n_kv_heads``, ``head_dim``,
    ``hidden_size``, ``loop_style`` (or ``step_fn`` with loop_style="custom").
    """

    name: str = "custom"
    loop_style: str = "repeat_stack"
    hidden_size: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    n_prelude_slots: int = 0
    n_coda_slots: int = 0
    default_passes: int = 4
    activation_kind: str = "signed"
    # embed + prelude: (ids, pos, kv_for_prelude_slot_j: Callable[[int], tuple]) -> pre
    embed_prelude: Optional[Callable] = None
    # list of callables layer(x, pos, kv, k_capture) -> (x, SnapAct|None)
    core_layers: List[Callable] = field(default_factory=list)
    # coda + head: (h, pre, pos, kv_for_coda_slot_j) -> logits
    coda_head: Optional[Callable] = None
    # pass input for loop_style == "custom": (pre, h_prev, p) -> x ;  presets use the modules below
    step_fn: Optional[Callable] = None
    inject: Optional[Callable] = None        # prelude_injected: Linear(2d -> d) on cat(state, pre)
    message_fn: Optional[Callable] = None    # restart_with_messages: (pre, h_prev) -> x
    init_state_fn: Optional[Callable] = None
    mlp_width: Dict[int, int] = field(default_factory=dict)
    permute_fn: Optional[Callable] = None    # (layer, perm) -> None
    reference_forward: Optional[Callable] = None  # (ids, passes) -> logits
    conv_dims: Optional[Dict[str, int]] = None
    conv_kernel: int = 4
    dtype: torch.dtype = torch.float32
    device: Any = "cuda"

    def missing(self) -> List[str]:
        req = ["embed_prelude", "core_layers", "coda_head", "hidden_size", "n_kv_heads", "head_dim",
               "reference_forward"]
        out = [f for f in req if not getattr(self, f)]
        if self.loop_style not in LOOP_STYLES:
            out.append("loop_style")
        if self.loop_style == "custom" and self.step_fn is None:
            out.append("step_fn")
        if self.loop_style == "prelude_injected" and self.inject is None:
            out.append("inject")
        if self.loop_style == "restart_with_messages" and self.message_fn is None:
            out.append("message_fn")
        return out


class GenericAdapter(LoopedAdapter):
    """Adapter built from a LoopSpec. Uses whole-layer snapshots (split_mlp=False): the entry layer
    runs in full, its snapshot units are read from the captured activations, and on proceed the
    layer's output is reused as-is (zero waste)."""

    split_mlp = False

    def __init__(self, spec: LoopSpec):
        super().__init__()
        miss = spec.missing()
        if miss:
            raise MCFGError("AUTODETECT_FAILED", f"LoopSpec is missing: {', '.join(miss)}")
        self.spec = spec
        self.name = spec.name
        self.activation_kind = spec.activation_kind
        self.n_core = len(spec.core_layers)
        self.hidden_size = spec.hidden_size
        self.default_passes = spec.default_passes
        for i in range(self.n_core):
            w = spec.mlp_width.get(i, 0)
            self.mlp_width[i] = w
            self.snap_k[i] = w
        self.max_passes = spec.default_passes
        self.dtype = spec.dtype
        self.device = torch.device(spec.device)

    def new_cache(self, batch, max_len, max_passes):
        self.max_passes = max_passes
        n = self.spec.n_prelude_slots + self.n_core * max_passes + self.spec.n_coda_slots
        return PassKVCache(n, batch, self.spec.n_kv_heads, self.spec.head_dim, max_len, self.dtype, self.device,
                           conv_dims=self.spec.conv_dims, conv_kernel=self.spec.conv_kernel)

    def core_slot(self, p, i):
        return self.spec.n_prelude_slots + p * self.n_core + i

    def prelude(self, ids, pos, cache, rows):
        return self.spec.embed_prelude(ids, pos, lambda j: (cache, j, rows))

    def init_state(self, pre):
        return None

    def pass_input(self, pre, h_prev, p):
        st = self.spec.loop_style
        if st == "custom":
            return self.spec.step_fn(pre, h_prev, p)
        if st == "repeat_stack":
            return pre if p == 0 else h_prev
        if st == "prelude_injected":
            s = (self.spec.init_state_fn(pre) if self.spec.init_state_fn else torch.zeros_like(pre)) if p == 0 else h_prev
            return self.spec.inject(torch.cat([s, pre], dim=-1))
        if st == "restart_with_messages":
            return pre if p == 0 else self.spec.message_fn(pre, h_prev)
        raise MCFGError("AUTODETECT_FAILED", f"unknown loop_style {st}")

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        return self.spec.core_layers[i](x, pos, (cache, self.core_slot(p, i), rows), self.snap_k[i] if capture else 0)

    def coda(self, h, pre, pos, cache, rows):
        base = self.spec.n_prelude_slots + self.n_core * self.max_passes
        return self.spec.coda_head(h, pre, pos, lambda j: (cache, base + j, rows))

    def reference_forward(self, ids, num_passes):
        return self.spec.reference_forward(ids, num_passes)

    def permute_layer(self, i, perm):
        if self.spec.permute_fn is None:
            raise NotImplementedError("LoopSpec.permute_fn not provided")
        self.spec.permute_fn(i, perm)


# ------------------------------------------------------------------------------- registry
_REGISTRY: Dict[str, Callable[[Any], LoopedAdapter]] = {}


def register(key: str):
    def deco(fn):
        _REGISTRY[key] = fn
        return fn
    return deco


def _family_key(model) -> Optional[str]:
    from .adapters.toy import ToyLoopedTransformer
    if isinstance(model, ToyLoopedTransformer):
        return "toy"
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    return getattr(cfg, "model_type", None)


def looks_looped(model) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    d = cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg)
    flat = dict(d)
    for v in d.values():
        if isinstance(v, dict):
            flat.update(v)
    return any(k in flat for k in LOOP_CONFIG_KEYS)


def resolve_adapter(model, spec: Optional[LoopSpec] = None) -> LoopedAdapter:
    if spec is not None:
        return GenericAdapter(spec)
    key = _family_key(model)
    if key == "toy":
        from .adapters.toy import ToyAdapter
        return ToyAdapter(model)
    _load_builtin_families()
    if key in _REGISTRY:
        return _REGISTRY[key](model)
    if not looks_looped(model):
        raise MCFGError("NOT_LOOPED", f"model_type={key!r} has no loop/recurrence settings in its config")
    raise MCFGError("AUTODETECT_FAILED",
                    f"looped model_type={key!r} is not a built-in family; provide a LoopSpec with fields: "
                    + ", ".join(LoopSpec().missing()))


def _load_builtin_families():
    """Import built-in HF adapters lazily (each may need a different transformers version)."""
    for mod in ("huginn", "ouro", "inkling_varloop"):
        try:
            __import__(f"mcfg.adapters.{mod}")
        except ImportError:
            pass
