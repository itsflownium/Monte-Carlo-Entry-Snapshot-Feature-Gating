"""TML varloop acceptance checks (run in the transformers>=5.24 env with -m real)."""
import pytest
import torch

import mcfg
from mcfg.api import verify_equivalence
from mcfg.config import GateConfig, Thresholds
from mcfg.spec import resolve_adapter

pytestmark = pytest.mark.real
NEG, POS = float("-inf"), float("inf")
import os
NAME = os.environ.get("MCFG_TML_MODEL", "thinkingmachines/TML-d24-varloop-research")


@pytest.fixture(scope="module")
def tml():
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    m = AutoModelForMultimodalLM.from_pretrained(NAME, dtype=torch.bfloat16, device_map="cuda").eval()
    return m, AutoTokenizer.from_pretrained(NAME)


def test_equivalence_within_model_noise_floor(tml):
    m, _ = tml
    ad = resolve_adapter(m)
    rep = verify_equivalence(ad, passes=(1, 3) if "Mini" in NAME else (1, 3, 5), T=16, vocab=50000)
    for P, r in rep.items():
        assert r["ok"] and r["noise_floor"] is not None, (P, r)


def test_forced_proceed_and_halt(tml):
    m, tok = tml
    ad = resolve_adapter(m)
    for i in range(ad.n_core):
        ad.snap_k[i] = 128
    ids = tok("The quick brown fox jumps over the lazy dog. In 1969, the first", return_tensors="pt").input_ids.cuda()
    off = mcfg.MCFGGenerator(ad, GateConfig(mode="off", max_passes=5)).generate(ids, max_new_tokens=12)
    pro = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, min_passes=3, thresholds=Thresholds(NEG, NEG, POS, NEG))).generate(ids, max_new_tokens=12)
    assert (off.sequences == pro.sequences).float().mean().item() >= 0.95, (tok.decode(off.sequences[0]), tok.decode(pro.sequences[0]))
    halt = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, min_passes=3, thresholds=Thresholds(NEG, POS, POS, NEG))).generate(ids, max_new_tokens=8)
    assert halt.telemetry.summary()["avg_passes"] == 3.0
    mid = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, min_passes=3, use_stage0=False, thresholds=Thresholds(NEG, NEG, POS, POS))).generate(ids, max_new_tokens=8)
    assert all(s == "mid" for row in mid.telemetry.stage for s in row)
    # left-padded batch matches the unpadded row
    a = tok("Hello, my name is", return_tensors="pt").input_ids.cuda()
    b = tok("The weather today in Paris is quite", return_tensors="pt").input_ids.cuda()
    pad = b.shape[1] - a.shape[1]
    batch = torch.cat([torch.cat([torch.zeros(1, pad, dtype=a.dtype, device=a.device), a], 1), b])
    mask = torch.ones_like(batch); mask[0, :pad] = 0
    gen = mcfg.MCFGGenerator(ad, GateConfig(mode="off", max_passes=3))
    out = gen.generate(batch, attention_mask=mask, max_new_tokens=6)
    solo = gen.generate(a, max_new_tokens=6)
    assert (out.sequences[0, b.shape[1]:] == solo.sequences[0, a.shape[1]:]).float().mean().item() >= 0.8


def test_graph_mode_matches_eager(tml):
    m, tok = tml
    ad = resolve_adapter(m)
    native_moe_forward = ad.lm.layers[0].mlp.forward
    for i in range(ad.n_core):
        ad.snap_k[i] = 128
    ids = tok("Water boils at 100 degrees Celsius because", return_tensors="pt").input_ids.cuda()
    for cfg in (dict(mode="off"), dict(min_passes=3, thresholds=Thresholds(NEG, NEG, POS, NEG))):
        e = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, cuda_graphs=False, **cfg)).generate(ids, max_new_tokens=20)
        graph = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, cuda_graphs=True, **cfg))
        g = graph.generate(ids, max_new_tokens=20)
        assert graph._graphed.n_replayed > 0
        assert ad.lm.layers[0].mlp.forward == native_moe_forward
        agree = (e.sequences == g.sequences).float().mean().item()
        assert agree >= 0.95, (tok.decode(e.sequences[0]), tok.decode(g.sequences[0]))


def test_partial_halts_in_a_batch(tml):
    """Some rows halt at the entry snapshot while others finish the pass (cache shim must follow rows)."""
    m, tok = tml
    ad = resolve_adapter(m)
    for i in range(ad.n_core):
        ad.snap_k[i] = 128
    ids = torch.cat([tok("The capital of France is", return_tensors="pt").input_ids,
                     tok("Two plus two equals four", return_tensors="pt").input_ids], 0)[:, :5].cuda()
    gen = mcfg.MCFGGenerator(ad, GateConfig(max_passes=5, min_passes=3, use_stage0=False, cuda_graphs=False,
                                            thresholds=Thresholds(NEG, 0.0, POS, 0.0)))
    def score(feats, stage):  # row 0 always quiet, row 1 always busy
        n = next(iter(feats.values())).shape[0]
        return torch.tensor([-1.0, 1.0][:n], device="cuda") if n == 2 else torch.ones(n, device="cuda")
    gen._score = score
    out = gen.generate(ids, max_new_tokens=6)
    assert all(r[0] == 3 and r[1] == 5 for r in out.telemetry.passes), out.telemetry.passes
    solo = mcfg.MCFGGenerator(ad, GateConfig(mode="off", max_passes=5, cuda_graphs=False)).generate(ids[1:], max_new_tokens=6)
    assert (out.sequences[1] == solo.sequences[0]).float().mean().item() >= 0.9
