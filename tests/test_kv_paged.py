import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.config import GateConfig, Thresholds
from mcfg.kv_carry import IndexedPassKVCache, PassKVCache, kv_storage
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG, POS = float("-inf"), float("inf")


def test_factory_switches_storage():
    with kv_storage("indexed"):
        c = PassKVCache(4, 2, 2, 8, 16, torch.float32, DEV)
    assert isinstance(c, IndexedPassKVCache)
    assert type(PassKVCache(4, 2, 2, 8, 16, torch.float32, DEV)) is PassKVCache


@pytest.mark.parametrize("variant", [dict(), dict(conv=True), dict(n_experts=4, top_k=2, d_expert=64)])
@pytest.mark.parametrize("th", [Thresholds(NEG, NEG, POS, NEG), Thresholds(NEG, POS, POS, NEG), Thresholds(NEG, NEG, POS, POS)])
@pytest.mark.parametrize("policy", ["fill", "mask"])
def test_indexed_matches_dense(variant, th, policy):
    model = make_toy("toy-tiny", device=DEV, **variant)
    ad = ToyAdapter(model)
    for i in range(ad.n_core):
        ad.snap_k[i] = 32
    ids = torch.randint(0, model.cfg.vocab, (2, 7), device=DEV)
    kw = dict(max_passes=4, min_passes=1, thresholds=th, kv_policy=policy, cuda_graphs=False)
    d = MCFGGenerator(ad, GateConfig(kv_storage="dense", **kw)).generate(ids, max_new_tokens=10, return_logits=True)
    g = MCFGGenerator(ad, GateConfig(kv_storage="indexed", **kw))
    i = g.generate(ids, max_new_tokens=10, return_logits=True)
    assert isinstance(g.last_cache, IndexedPassKVCache)
    assert torch.equal(d.sequences, i.sequences)
    for a, b in zip(d.logits, i.logits):
        assert torch.allclose(a, b, atol=1e-5)
    assert d.telemetry.passes == i.telemetry.passes


def test_halted_tokens_add_no_kv_memory():
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    for i in range(ad.n_core):
        ad.snap_k[i] = 32
    ids = torch.randint(0, model.cfg.vocab, (1, 8), device=DEV)
    g = MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, thresholds=Thresholds(NEG, POS, POS, NEG),
                                     kv_storage="indexed", cuda_graphs=False))
    g.generate(ids, max_new_tokens=12)
    c = g.last_cache
    # 11 decode tokens halted after 1 pass: their passes 2-4 slots alias pass 1 (only the half-written
    # entry-layer snapshot rows of pass 2 were physically written and are now unreferenced)
    assert c.physical_rows() < c.dense_rows()
    saved = 1 - c.physical_rows() / c.dense_rows()
    assert saved > 0.3, saved
