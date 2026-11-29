"""Real-model acceptance checks (run with -m real in the matching environment)."""
import os

import pytest
import torch

import mcfg
from mcfg.api import teacher_forced_logits, verify_equivalence
from mcfg.config import GateConfig, Thresholds
from mcfg.spec import resolve_adapter

pytestmark = pytest.mark.real
NEG, POS = float("-inf"), float("inf")


def _load(name, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(trust_remote_code=True)
    try:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
    return m.cuda().eval(), AutoTokenizer.from_pretrained(name, trust_remote_code=True)


MODELS = os.environ.get("MCFG_REAL_MODELS", "tomg-group-umd/huginn-0125,ByteDance/Ouro-1.4B-Thinking").split(",")


@pytest.mark.parametrize("name", MODELS)
def test_equivalence_fp32_and_bf16(name):
    for dtype in (torch.float32, torch.bfloat16):
        m, tok = _load(name, dtype)
        ad = resolve_adapter(m)
        rep = verify_equivalence(ad, passes=(1, 3), T=16, vocab=1000)
        for P, r in rep.items():
            assert r["ok"], (dtype, P, r)
            if dtype == torch.float32:
                assert r["rel"] < 1e-3, r
        del m, ad
        torch.cuda.empty_cache()


@pytest.mark.parametrize("name", MODELS)
def test_forced_proceed_and_halt_on_real_model(name):
    m, tok = _load(name, torch.bfloat16)
    gen = mcfg.wrap(m, verify=False, config=GateConfig(mode="off", max_passes=4))
    ad = gen.adapter
    for i in range(ad.n_core):
        ad.snap_k[i] = 256
    ids = tok("The quick brown fox jumps over the lazy dog. In 1969, the first", return_tensors="pt").input_ids.cuda()
    off = mcfg.MCFGGenerator(ad, GateConfig(mode="off", max_passes=4)).generate(ids, max_new_tokens=12)
    proceed = mcfg.MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, thresholds=Thresholds(NEG, NEG, POS, NEG))).generate(ids, max_new_tokens=12)
    # bf16 split-MLP accumulation can differ slightly; require near-identical greedy text
    agree = (off.sequences == proceed.sequences).float().mean().item()
    assert agree >= 0.95, (tok.decode(off.sequences[0]), tok.decode(proceed.sequences[0]))
    halt = mcfg.MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=2, thresholds=Thresholds(NEG, POS, POS, NEG))).generate(ids, max_new_tokens=8)
    assert halt.telemetry.summary()["avg_passes"] == 2.0
    assert halt.sequences.shape[1] == ids.shape[1] + 8


@pytest.mark.parametrize("name", MODELS)
def test_graph_mode_matches_eager(name):
    m, tok = _load(name, torch.bfloat16)
    ad = resolve_adapter(m)
    for i in range(ad.n_core):
        ad.snap_k[i] = 256
    ids = tok("Water boils at 100 degrees Celsius because", return_tensors="pt").input_ids.cuda()
    P = 4 if "Ouro" in name else 8
    for cfg in (dict(mode="off"), dict(min_passes=1, thresholds=Thresholds(NEG, NEG, POS, NEG))):
        e = mcfg.MCFGGenerator(ad, GateConfig(max_passes=P, cuda_graphs=False, **cfg)).generate(ids, max_new_tokens=20)
        g = mcfg.MCFGGenerator(ad, GateConfig(max_passes=P, cuda_graphs=True, **cfg)).generate(ids, max_new_tokens=20)
        agree = (e.sequences == g.sequences).float().mean().item()
        assert agree >= 0.95, (tok.decode(e.sequences[0]), tok.decode(g.sequences[0]))
