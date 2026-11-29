"""Quantized formats (GPTQ, GGUF): load-time support and permute-then-quantize export."""
from __future__ import annotations


def export_model(model_name, fmt, output, calibration=None, bits=4, say=print):
    if fmt == "gptq":
        from .gptq import export_gptq
        return export_gptq(model_name, output, calibration=calibration, bits=bits, say=say)
    if fmt == "gguf":
        from .gguf import export_gguf
        return export_gguf(model_name, output, calibration=calibration, qtype="Q4_0" if bits == 4 else "Q8_0", say=say)
    raise ValueError(fmt)
