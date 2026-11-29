import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.automode import apply_choice, select_mode
from mcfg.calibration import Calibrator
from mcfg.config import GateConfig

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _setup():
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    cfg = GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 512, (1, 48), generator=g).to(DEV) for _ in range(6)]
    cal = Calibrator(ad, cfg).run(prompts)
    texts = [torch.randint(0, 512, (1, 24), generator=g).to(DEV) for _ in range(3)]
    return ad, cal, texts


def test_report_structure_and_never_worse():
    ad, cal, texts = _setup()
    rep = select_mode(ad, cal, texts, GateConfig(max_passes=4, min_passes=1), batch_sizes=(1, 4), new_tokens=8)
    modes = {r["mode"] for r in rep["results"]}
    assert {"off", "mcfg", "stage0"} <= modes
    off = next(r for r in rep["results"] if r["mode"] == "off")
    for b, ch in rep["choice"].items():
        chosen = next(r for r in rep["results"] if r["mode"] == ch["mode"] and r.get("kv_policy") == ch.get("kv_policy")
                      and r.get("chunk") == ch.get("chunk") and r.get("thresholds") == ch.get("thresholds")
                      and r.get("use_mid") == ch.get("use_mid") and r.get("use_stage0") == ch.get("use_stage0"))
        # never worse: chosen mode meets the quality tolerance and is not slower than off
        assert chosen["ppl"] <= off["ppl"] * (1 + rep["tolerance"]) + 1e-9
        assert chosen["ms_per_token"][b] <= off["ms_per_token"][b] + 1e-9
    cfg = apply_choice(GateConfig(max_passes=4, min_passes=1), rep, 2)
    assert cfg.mode in modes
    # gated modes were tried with every calibrated threshold set
    assert {r.get("thresholds") for r in rep["results"] if r["mode"] == "mcfg"} == {"conservative", "balanced", "fast"}


def test_impossible_tolerance_falls_back_to_off():
    ad, cal, texts = _setup()
    rep = select_mode(ad, cal, texts, GateConfig(max_passes=4, min_passes=1), batch_sizes=(1,), new_tokens=8,
                      speed_margin=10.0)  # demand an impossible speedup
    assert rep["choice"][1]["mode"] == "off"
