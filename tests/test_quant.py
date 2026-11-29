"""GPTQ and GGUF (Phase 3) on the toy model."""
import numpy as np
import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.api import verify_equivalence
from mcfg.config import GateConfig, Thresholds
from mcfg.quant.gptq import (QuantLinear, dequantize, gptq_quantize, pack_cols, pack_gptq, pack_rows,
                             quantize_linear, quantize_model, unpack_cols, unpack_rows)
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG, POS = float("-inf"), float("inf")


def test_pack_roundtrip():
    c = torch.randint(0, 16, (64, 40), dtype=torch.int32)
    assert torch.equal(unpack_rows(pack_rows(c)), c)
    c2 = torch.randint(0, 16, (5, 64), dtype=torch.int32)
    assert torch.equal(unpack_cols(pack_cols(c2)), c2)


def _corr_inputs(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g) / d ** 0.5
    return (torch.randn(n, d, generator=g) @ A + 0.1 * torch.randn(n, d, generator=g)).to(DEV)


def test_gptq_beats_round_to_nearest_on_output_error():
    d_in, d_out = 256, 128
    X = _corr_inputs(2048, d_in)
    W = torch.randn(d_out, d_in, device=DEV) / d_in ** 0.5
    H = 2 * X.t() @ X / X.shape[0]
    codes, s, z, g = gptq_quantize(W, H)
    Wq = dequantize(**pack_gptq(codes, s, z, g, dtype=torch.float32)).float()
    # round-to-nearest with the same grid family (damp-free GPTQ with identity Hessian == RTN)
    c2, s2, z2, g2 = gptq_quantize(W, torch.eye(d_in, device=DEV) * 1e3)
    Wr = dequantize(**pack_gptq(c2, s2, z2, g2, dtype=torch.float32)).float()
    err_gptq = (X @ (Wq - W).t()).pow(2).mean()
    err_rtn = (X @ (Wr - W).t()).pow(2).mean()
    assert err_gptq < 0.8 * err_rtn, (err_gptq, err_rtn)


def test_quantlinear_permutations_are_exact():
    lin = torch.nn.Linear(256, 128, bias=False).to(DEV)
    X = _corr_inputs(512, 256)
    q = quantize_linear(lin, 2 * X.t() @ X / 512)
    W0 = q.weight.float().clone()
    po = torch.randperm(128)
    q.permute_out_(po)
    assert torch.equal(q.weight.float(), W0[po.to(DEV)])
    pi = torch.randperm(256)
    q.permute_in_(pi)
    assert torch.equal(q.weight.float(), W0[po.to(DEV)][:, pi.to(DEV)])


def _toy_prompts(n=4):
    g = torch.Generator().manual_seed(0)
    return [torch.randint(0, 1024, (1, 64), generator=g).to(DEV) for _ in range(n)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gptq_toy_model_runs_through_mcfg():
    model = make_toy("toy-small", device=DEV, dtype=torch.float32)
    ad = ToyAdapter(model)
    ids = torch.randint(0, 1024, (1, 12), device=DEV)
    before = ad.reference_forward(ids, 3)
    names = quantize_model(model, lambda x: ad.reference_forward(x, 3), _toy_prompts(), say=lambda *a: None)
    assert names and all(isinstance(model.get_submodule(n), QuantLinear) for n in names)
    after = ad.reference_forward(ids, 3)
    rel = ((after - before).norm() / before.norm()).item()
    assert rel < 0.2, rel  # 4-bit quantization noise, not garbage
    verify_equivalence(ad, passes=(1, 3), vocab=1024)  # the wrapper still matches the (quantized) model
    for graphs in (False, True):
        out = MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, cuda_graphs=graphs,
                                           thresholds=Thresholds(NEG, NEG, POS, NEG))).generate(ids, max_new_tokens=8)
        assert out.sequences.shape == (1, 20)


def test_gguf_roundtrip_and_permutation_rules(tmp_path):
    gguf = pytest.importorskip("gguf")
    from mcfg.quant.gguf import permute_rows_quantized, read_gguf, requantize_permute_error, write_gguf
    model = make_toy("toy-small", device="cpu", dtype=torch.float32)
    sd = model.state_dict()
    path, n_q = write_gguf(sd, str(tmp_path / "toy"), {"mcfg.source_model": "toy", "mcfg.model_type": "toy"}, "Q8_0")
    assert n_q > 0
    meta, back = read_gguf(path)
    assert meta["mcfg.model_type"] == "toy"
    for k, v in sd.items():
        b = torch.from_numpy(back[k])
        assert b.shape == v.shape, k
        tol = 0.02 * v.abs().max().item() + 1e-3
        assert (b - v).abs().max().item() <= tol, k
    # rows of a block-quantized weight move with their blocks: exact
    W = sd["core.0.w_up.weight"].numpy()
    T = gguf.GGMLQuantizationType.Q8_0
    q = gguf.quants.quantize(W, T)
    perm = np.random.permutation(W.shape[0])
    assert np.array_equal(gguf.quants.dequantize(permute_rows_quantized(q, perm), T),
                          gguf.quants.dequantize(q, T)[perm])
    # columns break blocks: requantization introduces measurable error
    assert requantize_permute_error(W, np.random.permutation(W.shape[1])) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("shape", [(256, 128), (200, 136), (1024, 72)])
def test_fast_dequant_is_bit_identical(shape):
    """The Triton dequant must reproduce the reference PyTorch dequant exactly, including after the
    exact unit permutations (permuted g_idx, unpacked/repacked zeros)."""
    from mcfg.kernels.gptq_dequant import dequantize_fast
    d_in, d_out = shape
    lin = torch.nn.Linear(d_in, d_out, bias=False).to(DEV)
    X = _corr_inputs(512, d_in)
    q = quantize_linear(lin, 2 * X.t() @ X / 512)
    q.permute_in_(torch.randperm(d_in))
    q.permute_out_(torch.randperm(d_out))
    for dt in (torch.bfloat16, torch.float16):
        ref = dequantize(q.qweight, q.qzeros, q.scales, q.g_idx).to(dt)
        fast = dequantize_fast(q.qweight, q.qzeros, q.scales, q.g_idx, dt)
        assert fast.dtype == ref.dtype and torch.equal(fast, ref)


def test_collect_hessians_ignores_non_target_linears():
    """Linears that are not quantization targets (gates, heads) must pass through untouched."""
    from mcfg.quant.gptq import collect_hessians
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 8)).to(DEV)
    H = collect_hessians(net, lambda x: net(x), [torch.randn(16, 64, device=DEV)], ["0"])
    assert set(H) == {"0"} and H["0"].shape == (64, 64)
