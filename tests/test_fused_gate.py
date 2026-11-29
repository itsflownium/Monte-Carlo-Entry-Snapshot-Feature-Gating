import pytest
import torch

from mcfg.adapters.base import SnapAct
from mcfg.gate import snapshot_scores
from mcfg.kernels.gate_fused import gate_scores, gate_scores_reference

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 32), (7, 96), (64, 1152), (3, 2000)])
@pytest.mark.parametrize("signed", [True, False])
def test_kernel_matches_reference(dtype, shape, signed):
    torch.manual_seed(0)
    a_new = torch.randn(*shape, device=DEV).to(dtype)
    a_old = (a_new.float() + 0.3 * torch.randn(*shape, device=DEV)).to(dtype)
    for use_delta in (False, True):
        n1, d1, h1 = gate_scores(a_new, a_old, 0.5, 0.2, use_delta, signed)
        n2, d2, h2 = gate_scores_reference(a_new, a_old, 0.5, 0.2, use_delta, signed)
        assert torch.allclose(n1, n2, atol=1e-6)
        assert torch.allclose(d1, d2, rtol=1e-4, atol=1e-5)
        assert torch.equal(h1, h2)


def test_kernel_agrees_with_gate_module():
    a_new = torch.randn(5, 64, device=DEV)
    a_old = torch.randn(5, 64, device=DEV)
    n, d, _ = gate_scores(a_new, a_old, 0.4, 0.0, False, True)
    ref = snapshot_scores(SnapAct(a_new), SnapAct(a_old), 0.4, True)
    assert torch.allclose(n, ref["ternary"], atol=1e-6)
    assert torch.allclose(d, ref["delta"], rtol=1e-4)


def test_infinite_thresholds():
    a = torch.randn(4, 64, device=DEV)
    _, _, h = gate_scores(a, a, 0.5, float("inf"), True, True)
    assert bool(h.all())
    _, _, h = gate_scores(a, a, 0.5, float("-inf"), True, True)
    assert not bool(h.any())


def test_generator_kernel_path_matches_python_path():
    from mcfg.adapters.toy import ToyAdapter, make_toy
    from mcfg.calibration import Calibrator
    from mcfg.config import GateConfig
    from mcfg.wrapper import MCFGGenerator
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    cfg = GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 512, (1, 48), generator=g).to(DEV) for _ in range(6)]
    cal = Calibrator(ad, cfg).run(prompts)
    ids = torch.randint(0, 512, (3, 10), device=DEV)
    for preset in ("balanced", "fast"):
        a = MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, preset=preset), cal)
        b = MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, preset=preset), cal)
        b.use_kernel = False
        oa, ob = a.generate(ids, max_new_tokens=10), b.generate(ids, max_new_tokens=10)
        assert torch.equal(oa.sequences, ob.sequences)
        assert oa.telemetry.passes == ob.telemetry.passes
