"""Adapter protocol: how the MCFG wrapper drives a looped model one pass / one layer at a time.

An adapter exposes a looped model as:  prelude -> (pass_input -> core layers) x passes -> coda.
Every core layer can run in three ways:

* ``core_layer``          full layer (optionally capturing snapshot units for later comparison)
* ``core_layer_snapshot`` attention + MLP units ``0:k`` only  (the cheap, reusable snapshot)
* ``core_layer_finish``   the rest of the MLP, completing exactly the same output as ``core_layer``

Adapters that cannot split a layer set ``split_mlp = False``; the wrapper then uses a whole entry
layer as the snapshot (still 100% reused on proceed).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from ..kv_carry import PassKVCache


@dataclass
class SnapAct:
    """Activations of the snapshot units of one layer for a set of tokens."""

    act: torch.Tensor                       # dense: [N, k]; MoE: [N, K, k]
    y: Optional[torch.Tensor] = None        # residual-space MLP output of the snapshot units [N, d]
    experts: Optional[torch.Tensor] = None  # MoE: routed expert ids [N, K]
    router: Optional[torch.Tensor] = None   # MoE: router scores [N, E]
    weights: Optional[torch.Tensor] = None  # MoE: routing weights [N, K]

    def select(self, rows: torch.Tensor) -> "SnapAct":
        f = lambda t: None if t is None else t.index_select(0, rows)
        return SnapAct(f(self.act), f(self.y), f(self.experts), f(self.router), f(self.weights))


@dataclass
class Snapshot:
    """In-flight state of a layer whose MLP has only run units 0:k."""

    layer: int
    snap: SnapAct
    resume: Dict[str, Any] = field(default_factory=dict)  # adapter-private data needed to finish


class LoopedAdapter(abc.ABC):
    name: str = "base"
    activation_kind: str = "signed"     # "signed" (SwiGLU/GeGLU/...) or "nonneg" (ReLU)
    is_moe: bool = False
    split_mlp: bool = True
    n_core: int
    hidden_size: int
    default_passes: int
    supported_transformers: Optional[str] = None  # e.g. ">=5.24" or "<4.56"

    def __init__(self):
        self.snap_k: Dict[int, int] = {}       # core layer -> snapshot size k
        self.mlp_width: Dict[int, int] = {}    # core layer -> MLP hidden width (per expert for MoE)

    # ------------------------------------------------------------------ cache layout
    @abc.abstractmethod
    def new_cache(self, batch: int, max_len: int, max_passes: int) -> Any: ...

    @abc.abstractmethod
    def core_slot(self, p: int, i: int) -> int:
        """Cache slot of core layer i on pass p (0-based)."""

    # ------------------------------------------------------------------ pieces of a step
    @abc.abstractmethod
    def prelude(self, ids: torch.Tensor, pos: int, cache, rows) -> Any:
        """Embed + prelude layers. Returns an opaque prelude state ``pre`` (row-indexable)."""

    @abc.abstractmethod
    def init_state(self, pre) -> Any: ...

    @abc.abstractmethod
    def pass_input(self, pre, h_prev, p: int) -> torch.Tensor: ...

    @abc.abstractmethod
    def core_layer(self, i: int, x: torch.Tensor, p: int, pos: int, cache, rows,
                   capture: bool = False):
        """Run full core layer i on pass p. Returns (x_out, SnapAct or None)."""

    def core_range(self, i0: int, i1: int, x: torch.Tensor, p: int, pos: int, cache, rows,
                   capture: tuple = ()):
        """Run core layers i0..i1-1 in full. Returns (x, {layer: SnapAct}) for layers in ``capture``."""
        snaps = {}
        for i in range(i0, i1):
            x, s = self.core_layer(i, x, p, pos, cache, rows, capture=i in capture)
            if s is not None:
                snaps[i] = s
        return x, snaps

    def core_layer_snapshot(self, i, x, p, pos, cache, rows) -> Snapshot:
        raise NotImplementedError

    def core_layer_finish(self, snap: Snapshot) -> torch.Tensor:
        raise NotImplementedError

    @abc.abstractmethod
    def coda(self, h: torch.Tensor, pre, pos: int, cache, rows) -> torch.Tensor:
        """Coda + norm + LM head -> logits [b, S, V]."""

    def select_pre(self, pre, rows: torch.Tensor):
        """Row-select an opaque prelude state."""
        if isinstance(pre, torch.Tensor):
            return pre.index_select(0, rows)
        if isinstance(pre, dict):
            return {k: (v.index_select(0, rows) if isinstance(v, torch.Tensor) and v.dim() > 0 else v)
                    for k, v in pre.items()}
        raise NotImplementedError

    # ------------------------------------------------------------------ optional extras
    graph_safe: bool = False  # all single-token decode pieces are CUDA-graph capturable

    def enable_graph_mode(self):
        """Hook called once when the adapter is wrapped by GraphedAdapter."""

    def state_vec(self, h: torch.Tensor) -> torch.Tensor:
        """The part of a pass state used for state-delta features (default: all of it)."""
        return h

    def stage0_features(self, pre, h_prev, h_prev2, p) -> Dict[str, torch.Tensor]:
        """Near-free features available before pass p (e.g. message-gate lookahead). Default: none."""
        return {}

    def reference_forward(self, ids: torch.Tensor, num_passes: int) -> torch.Tensor:
        """The model's own full-sequence forward at fixed depth -> logits [B, T, V]."""
        raise NotImplementedError

    # ------------------------------------------------------------------ cost model
    def layer_cost(self, ctx_len: int) -> Dict[str, float]:
        """FLOPs per token for one core layer: {'attn': .., 'mlp': ..}. Used for telemetry."""
        return {"attn": 1.0, "mlp": 1.0}

    def prelude_coda_cost(self, ctx_len: int) -> float:
        return 0.0

    def coda_cost(self, ctx_len: int) -> float:
        """FLOPs to run the coda + LM head once (what coda-confidence / logit-KL baselines pay per check)."""
        return 0.5 * self.prelude_coda_cost(ctx_len)

    # ------------------------------------------------------------------ permutation hooks
    def permute_layer(self, i: int, perm: torch.Tensor):
        """Permute core layer i's MLP hidden units in place (dense: [F]; MoE: [E, Fe])."""
        raise NotImplementedError

    def mlp_handles(self) -> Dict[int, Any]:
        """Core layer -> object accepted by mcfg.permutation.permute_layer()."""
        return {}
