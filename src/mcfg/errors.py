"""Stable error codes with a suggested next action (consumed by humans and coding agents)."""
from __future__ import annotations


class MCFGError(RuntimeError):
    CODES = {
        "NOT_LOOPED": "This model does not reuse a core block across passes; MCFG only supports looped / recurrent-depth models.",
        "AUTODETECT_FAILED": "Could not resolve the model layout automatically; pass a LoopSpec (see AGENTS.md).",
        "EQUIVALENCE_MISMATCH": "The wrapper's fixed-depth output differs from the model's own forward; fix the LoopSpec/step_fn.",
        "TRANSFORMERS_VERSION": "The installed transformers version is outside the adapter's supported range.",
        "NO_GPU": "No CUDA GPU detected.",
        "CALIBRATION_MISSING": "No calibration found for this model; run `mcfg calibrate`.",
        "GUARDRAIL": "Refusing an expensive or outward-facing action without the matching explicit flag.",
    }

    def __init__(self, code: str, detail: str = "", hint: str = ""):
        self.code = code
        self.detail = detail
        self.hint = hint or self.CODES.get(code, "")
        super().__init__(f"{code}: {detail}" + (f" | hint: {self.hint}" if self.hint else ""))

    def to_dict(self):
        return {"error": self.code, "detail": self.detail, "hint": self.hint}
