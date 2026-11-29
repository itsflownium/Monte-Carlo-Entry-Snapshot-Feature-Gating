"""CUDA-graph decode must reproduce eager decode exactly (same kernels, replayed)."""
import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.calibration import Calibrator
from mcfg.config import GateConfig, Thresholds
from mcfg.wrapper import MCFGGenerator

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
NEG, POS = float("-inf"), float("inf")


@pytest.mark.parametrize("variant", [dict(), dict(n_experts=8, top_k=2, d_expert=64), dict(conv=True),
                                     dict(loop_style="prelude_injected"), dict(loop_style="repeat_stack", n_prelude=0, n_coda=0)])
def test_graph_matches_eager_fixed_depth(variant):
    model = make_toy("toy-tiny", device="cuda", dtype=torch.bfloat16, **variant)
    ad = ToyAdapter(model)
    assert ad.graph_safe
    ids = torch.randint(0, model.cfg.vocab, (1, 9), device="cuda")
    eager = MCFGGenerator(ad, GateConfig(mode="off", max_passes=3, cuda_graphs=False)).generate(ids, max_new_tokens=12, return_logits=True)
    g = MCFGGenerator(ad, GateConfig(mode="off", max_passes=3, cuda_graphs=True))
    out = g.generate(ids, max_new_tokens=12, return_logits=True)
    assert g._graphed.n_captured > 0 and g._graphed.n_replayed > 0
    assert torch.equal(out.sequences, eager.sequences)
    for a, b in zip(out.logits, eager.logits):
        assert torch.allclose(a, b, atol=1e-2, rtol=1e-2)
    # second call reuses the persistent cache + graphs
    n = g._graphed.n_captured
    out2 = g.generate(ids, max_new_tokens=12)
    assert torch.equal(out2.sequences, eager.sequences)
    assert g._graphed.n_captured == n


@pytest.mark.parametrize("variant", [dict(), dict(n_experts=8, top_k=2, d_expert=64), dict(conv=True)])
@pytest.mark.parametrize("th", [Thresholds(NEG, NEG, POS, NEG), Thresholds(NEG, POS, POS, NEG), Thresholds(NEG, NEG, POS, POS)])
def test_graph_matches_eager_gated(variant, th):
    model = make_toy("toy-tiny", device="cuda", dtype=torch.bfloat16, **variant)
    ad = ToyAdapter(model)
    for i in range(ad.n_core):
        ad.snap_k[i] = 32
    ids = torch.randint(0, model.cfg.vocab, (1, 7), device="cuda")
    kw = dict(max_passes=4, min_passes=1, thresholds=th)
    eager = MCFGGenerator(ad, GateConfig(cuda_graphs=False, **kw)).generate(ids, max_new_tokens=10)
    graph = MCFGGenerator(ad, GateConfig(cuda_graphs=True, **kw)).generate(ids, max_new_tokens=10)
    assert torch.equal(graph.sequences, eager.sequences)
    assert graph.telemetry.passes == eager.telemetry.passes
    assert graph.telemetry.stage == eager.telemetry.stage


def test_graph_calibrated_gate_matches_eager():
    """fp32: graph replay must reproduce eager decisions exactly (no numerical slack)."""
    model = make_toy("toy-small", device="cuda", dtype=torch.float32)
    ad = ToyAdapter(model)
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 1024, (1, 64), generator=g).cuda() for _ in range(6)]
    cal = Calibrator(ad, GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)).run(prompts)
    for seed in range(3):
        ids = torch.randint(0, 1024, (1, 12), generator=torch.Generator().manual_seed(seed)).cuda()
        for preset in ("balanced", "fast"):
            kw = dict(max_passes=4, min_passes=1, preset=preset)
            e = MCFGGenerator(ad, GateConfig(cuda_graphs=False, **kw), cal).generate(ids, max_new_tokens=16)
            gr = MCFGGenerator(ad, GateConfig(cuda_graphs=True, **kw), cal).generate(ids, max_new_tokens=16)
            assert torch.equal(e.sequences, gr.sequences)
            assert e.telemetry.passes == gr.telemetry.passes
            assert e.telemetry.stage == gr.telemetry.stage


def test_teacher_forced_logits_are_not_aliased():
    """Logits returned per step must stay valid after later steps (graph buffers are reused)."""
    from mcfg.api import teacher_forced_logits
    model = make_toy("toy-tiny", device="cuda", dtype=torch.float32)
    ad = ToyAdapter(model)
    ids = torch.randint(0, model.cfg.vocab, (1, 10), device="cuda")
    ref = ad.reference_forward(ids, 3)
    got, _ = teacher_forced_logits(MCFGGenerator(ad, GateConfig(mode="off", max_passes=3, cuda_graphs=True)), ids)
    assert torch.allclose(got, ref, atol=1e-4)
