import math

import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.calibration import Calibrator, apply_calibration, auroc, load_calibration, save_calibration
from mcfg.config import GateConfig, PRESET_RECALL
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _prompts(vocab, n=6, T=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (1, T), generator=g).to(DEV) for _ in range(n)]


def test_auroc():
    s = torch.tensor([0.1, 0.4, 0.35, 0.8])
    y = torch.tensor([0, 0, 1, 1])
    assert abs(auroc(s, y) - 0.75) < 1e-6
    assert abs(auroc(torch.tensor([1.0, 1.0, 1.0, 1.0]), y) - 0.5) < 1e-6


@pytest.mark.parametrize("variant", [dict(), dict(n_experts=4, top_k=2, d_expert=64), dict(act="relu")])
def test_calibration_pipeline_end_to_end(tmp_path, variant):
    model = make_toy("toy-tiny", device=DEV, **variant)
    ad = ToyAdapter(model)
    cfg = GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)
    ids = torch.randint(0, model.cfg.vocab, (2, 10), device=DEV)
    before = ad.reference_forward(ids, 4)
    cal = Calibrator(ad, cfg, n_min=50).run(_prompts(model.cfg.vocab))
    after = ad.reference_forward(ids, 4)
    assert torch.allclose(before, after, atol=1e-5)  # permutation is exact
    for l, k in cal.snap_k.items():
        assert k % 32 == 0 or k == ad.mlp_width[l]
        assert k <= ad.mlp_width[l]
    for mode in ("mcfg",):
        for preset in PRESET_RECALL:
            th = cal.thresholds[f"{mode}:{preset}"]
            assert th["tau_high"] >= th["tau_low"]
            sim = cal.info["sim"][f"{mode}:{preset}"]
            # either meets the recall target or reports the closest achievable
            assert sim["false_halt"] <= 1 - PRESET_RECALL[preset] + 1e-6 or sim["avg_passes"] == 4.0
    # stricter presets never halt more than looser ones (in simulation)
    sims = cal.info["sim"]
    assert sims["mcfg:conservative"]["avg_passes"] >= sims["mcfg:fast"]["avg_passes"] - 1e-6
    # save / load / apply onto a fresh copy reproduces the permuted model
    path = tmp_path / "cal.json"
    save_calibration(cal, str(path))
    cal2 = load_calibration(str(path))
    fresh = make_toy("toy-tiny", device=DEV, **variant)
    ad2 = ToyAdapter(fresh)
    apply_calibration(ad2, cal2)
    for l in cal2.permutations:
        if ad.is_moe:
            assert torch.equal(model.core[l].gate_up, fresh.core[l].gate_up)
        else:
            assert torch.equal(model.core[l].w_up.weight, fresh.core[l].w_up.weight)
    # and the generator runs with the calibration (balanced preset)
    gen = MCFGGenerator(ad2, GateConfig(max_passes=4, min_passes=1), cal2)
    out = gen.generate(ids, max_new_tokens=8)
    assert out.sequences.shape == (2, 18)
    s = out.telemetry.summary()
    assert 1.0 <= s["avg_passes"] <= 4.0


def test_hybrid_mode_runs_and_is_deterministic():
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    cfg = GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)
    cal = Calibrator(ad, cfg).run(_prompts(model.cfg.vocab))
    cal_b = Calibrator(ToyAdapter(make_toy("toy-tiny", device=DEV)), cfg).run(_prompts(model.cfg.vocab))
    assert cal.hybrid is not None
    assert cal.hybrid["weights"] == pytest.approx(cal_b.hybrid["weights"], rel=1e-4, abs=1e-5)
    gen = MCFGGenerator(ad, GateConfig(mode="hybrid", max_passes=4, min_passes=1), cal)
    ids = torch.randint(0, model.cfg.vocab, (2, 10), device=DEV)
    out = gen.generate(ids, max_new_tokens=6)
    assert out.sequences.shape == (2, 16)
    # hybrid AUROC on calibration data is at least that of its best single input (it includes them)
    aucs = cal.info["auroc"]
    best_single = max(v for k2, v in aucs.items() if k2 != "state" and not math.isnan(v))
    assert cal.info["hybrid_auroc"]["entry"] >= best_single - 0.02
