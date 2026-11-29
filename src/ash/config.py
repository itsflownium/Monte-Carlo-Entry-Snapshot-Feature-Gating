"""Configuration for the ASH gate."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Literal, Optional

GateMode = Literal["off", "ash", "hybrid", "stage0", "random"]
ScoreKind = Literal["auto", "ternary", "binary", "delta"]
ActivationKind = Literal["auto", "signed", "nonneg"]
KVPolicy = Literal["fill", "mask"]
Preset = Literal["conservative", "balanced", "fast"]

# Recall targets on "still thinking" passes (fraction of useful passes that must NOT be cut).
PRESET_RECALL = {"conservative": 0.98, "balanced": 0.95, "fast": 0.90}


@dataclass
class Thresholds:
    """Decision thresholds. A score *below* a halt threshold halts; above tau_high proceeds."""

    tau_0: float = float("-inf")      # stage 0 (near-free signals): halt if score < tau_0
    tau_low: float = float("-inf")    # entry snapshot: halt if score < tau_low
    tau_high: float = float("inf")    # entry snapshot: proceed directly if score > tau_high
    tau_mid: float = float("-inf")    # mid-core snapshot: halt if score < tau_mid

    def to_dict(self):
        return dataclasses.asdict(self)


@dataclass
class GateConfig:
    mode: GateMode = "ash"
    score: ScoreKind = "auto"               # auto: ternary for signed activations, binary for ReLU
    activation_kind: ActivationKind = "auto"
    alpha: float = 0.5                      # firing threshold = alpha * per-layer RMS
    sample_frac: float = 0.10               # fraction of MLP units in the snapshot slice
    sentinel_ratio: float = 0.70            # fraction of the slice taken from top-leverage units
    align: int = 32                         # snapshot size is a multiple of this
    min_passes: int = 1
    max_passes: int = 4
    gate_prefill: bool = False              # prefill always runs fixed depth unless True
    use_stage0: bool = True
    use_mid: bool = True
    patience: int = 1                       # consecutive quiet checks required to halt
    check_every: int = 1                    # evaluate the gate every N passes (deep unrolls)
    chunk: int = 1                          # >1: decide once per chunk of decode steps (overhead fallback)
    kv_policy: KVPolicy = "fill"
    preset: Preset = "balanced"
    thresholds: Thresholds = field(default_factory=Thresholds)
    hybrid_weights: Optional[list] = None   # logistic weights for mode="hybrid" (fitted at calibration)
    hybrid_bias: float = 0.0
    hybrid_features: Optional[list] = None
    seed: int = 0
    cuda_graphs: bool = True                # replay batch-1 decode pieces as CUDA graphs when supported
    kv_storage: str = "dense"               # "dense" | "indexed" (pointer-based carry-forward, no copies)
    random_halt_prob: float = 0.0           # mode="random" (Checkpoint 1): halt w.p. q before pass random_halt_pass+1
    random_halt_pass: int = 1

    def to_dict(self):
        d = dataclasses.asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GateConfig":
        d = dict(d)
        th = d.pop("thresholds", None)
        cfg = cls(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}})
        if th is not None:
            cfg.thresholds = Thresholds(**th)
        return cfg

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "GateConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __post_init__(self):
        if self.mode == "mcfg":  # name before the rename to ASH
            self.mode = "ash"
