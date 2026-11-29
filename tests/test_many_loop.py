"""Patience, check stride, min_passes, stage 0, chunk mode and host-sync accounting."""
import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.config import GateConfig, Thresholds
from mcfg.permutation import round_k
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG, POS = float("-inf"), float("inf")


def _gen(**kw):
    model = make_toy("toy-tiny", device=DEV, loop_style="prelude_injected")
    ad = ToyAdapter(model)
    for i in range(ad.n_core):
        ad.snap_k[i] = round_k(ad.mlp_width[i], 0.25, 32)
    gen = MCFGGenerator(ad, GateConfig(**kw))
    return model, gen


def _always_quiet(feats, stage):
    n = next(iter(feats.values())).shape[0]
    return torch.full((n,), -1.0, device=DEV)


@pytest.mark.parametrize("min_passes,patience,check_every,expected", [
    (1, 1, 1, 1), (2, 1, 1, 2), (1, 2, 1, 2), (1, 3, 1, 3), (3, 2, 1, 4), (1, 1, 4, 1), (2, 1, 4, 2),
    (2, 2, 4, 6), (1, 2, 3, 4),
])
def test_patience_and_stride(min_passes, patience, check_every, expected):
    model, gen = _gen(max_passes=32, min_passes=min_passes, patience=patience, check_every=check_every,
                      use_stage0=False, use_mid=False, thresholds=Thresholds(NEG, 0.0, POS, NEG))
    gen._score = _always_quiet
    ids = torch.randint(0, model.cfg.vocab, (2, 5), device=DEV)
    out = gen.generate(ids, max_new_tokens=4)
    assert all(p == expected for row in out.telemetry.passes for p in row), out.telemetry.passes


def test_min_passes_never_violated():
    model, gen = _gen(max_passes=8, min_passes=3, thresholds=Thresholds(POS, POS, POS, POS))
    ids = torch.randint(0, model.cfg.vocab, (2, 5), device=DEV)
    out = gen.generate(ids, max_new_tokens=6)
    assert all(p == 3 for row in out.telemetry.passes for p in row)


def test_stage0_halts_skip_attention_and_snapshot():
    model, gen = _gen(max_passes=6, min_passes=2, thresholds=Thresholds(POS, NEG, POS, NEG))
    calls = {"snap": 0}
    orig = gen.adapter.core_layer_snapshot

    def counting(*a, **k):
        calls["snap"] += 1
        return orig(*a, **k)

    gen.adapter.core_layer_snapshot = counting
    ids = torch.randint(0, model.cfg.vocab, (1, 5), device=DEV)
    out = gen.generate(ids, max_new_tokens=5)
    assert all(s == "stage0" for row in out.telemetry.stage for s in row)
    assert all(p == 2 for row in out.telemetry.passes for p in row)
    assert calls["snap"] == 0
    # stage-0 halts waste nothing beyond the completed passes
    lc = gen.adapter.layer_cost(0)
    for row in out.telemetry.flops:
        assert row[0] == pytest.approx(2 * gen.adapter.n_core * (lc["attn"] + lc["mlp"]), rel=0.1)


def test_chunk_mode_reuses_decided_depth():
    model, gen = _gen(max_passes=4, min_passes=1, chunk=3, use_stage0=False, use_mid=False,
                      thresholds=Thresholds(NEG, 0.0, POS, NEG))
    gen._score = _always_quiet
    ids = torch.randint(0, model.cfg.vocab, (2, 5), device=DEV)
    out = gen.generate(ids, max_new_tokens=8)
    assert all(p == 1 for row in out.telemetry.passes for p in row)
    stages = [s for row in out.telemetry.stage for s in row]
    assert "fixed" in stages and "entry" in stages


def test_host_syncs_at_most_one_per_decision():
    model, gen = _gen(max_passes=4, min_passes=1, thresholds=Thresholds(NEG, NEG, POS, NEG))
    ids = torch.randint(0, model.cfg.vocab, (2, 5), device=DEV)
    out = gen.generate(ids, max_new_tokens=6)
    # decisions per step: stage0 (passes>=2), entry, mid  -> <= 3 per pass after min_passes
    assert out.telemetry.summary()["host_syncs_per_step"] <= 3 * 3


def test_gate_prefill_ablation():
    model, gen = _gen(max_passes=4, min_passes=1, gate_prefill=True, use_stage0=False, use_mid=False,
                      thresholds=Thresholds(NEG, 0.0, POS, NEG))
    gen._score = _always_quiet
    ids = torch.randint(0, model.cfg.vocab, (1, 7), device=DEV)
    out = gen.generate(ids, max_new_tokens=3)
    # prompt tokens 1..6 went through the gate and halted after 1 pass
    assert out.telemetry.prefill_passes == [[1]] * 6
    # off mode ignores gate_prefill: identical to the normal parallel prefill
    from mcfg.config import GateConfig
    a = MCFGGenerator(gen.adapter, GateConfig(mode="off", max_passes=4, gate_prefill=True)).generate(ids, max_new_tokens=5)
    b = MCFGGenerator(gen.adapter, GateConfig(mode="off", max_passes=4)).generate(ids, max_new_tokens=5)
    assert torch.equal(a.sequences, b.sequences)


def test_gate_prefill_forced_proceed_matches_parallel_prefill():
    model, gen = _gen(max_passes=3, min_passes=1, gate_prefill=True, thresholds=Thresholds(NEG, NEG, POS, NEG))
    ids = torch.randint(0, model.cfg.vocab, (2, 7), device=DEV)
    from mcfg.config import GateConfig
    ref = MCFGGenerator(gen.adapter, GateConfig(mode="off", max_passes=3)).generate(ids, max_new_tokens=5)
    out = gen.generate(ids, max_new_tokens=5)
    assert torch.equal(out.sequences, ref.sequences)
