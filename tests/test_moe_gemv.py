import pytest
import torch
import torch.nn.functional as F

from mcfg.kernels.moe_gemv import expert_gemv
from mcfg.mlp import MoEMLP, act_swiglu, make_softcapped_swiglu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gemv_matches_reference(dtype):
    E, R, C, M = 6, 300, 257, 11
    W = torch.randn(E, R, C, device="cuda", dtype=dtype)
    x = torch.randn(M, 100, device="cuda", dtype=dtype)
    e = torch.randint(0, E, (M,), device="cuda")
    out = expert_gemv(x, W, e, 17, 90, col_lo=33, n_cols=100)
    ref = torch.stack([F.linear(x[m:m+1].float(), W[e[m], 17:107, 33:133].float())[0] for m in range(M)])
    tol = 1e-3 if dtype == torch.float32 else 3e-2
    assert torch.allclose(out.float(), ref, atol=tol * 10, rtol=tol)


@pytest.mark.parametrize("act", ["swiglu", "softcap"])
def test_moe_paths_agree(act):
    """gemv (decode) path == per-expert loop path, for full / prefix / suffix."""
    E, Fe, d, N, K = 8, 192, 128, 5, 3
    fn = act_swiglu if act == "swiglu" else make_softcapped_swiglu(4.0, 25.0)
    gu = torch.randn(E, 2 * Fe, d, device="cuda") / d ** 0.5
    dn = torch.randn(E, d, Fe, device="cuda") / Fe ** 0.5
    m = MoEMLP(gu, dn, fn)
    x = torch.randn(N, d, device="cuda")
    idx = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(N)])
    w = torch.rand(N, K, device="cuda")
    MoEMLP.GEMV_MAX_PAIRS = 0      # force loop path
    a0, y0, yk0 = m.full(x, idx, w, 64)
    p0, ypre0 = m.prefix(x, idx, w, 64)
    MoEMLP.GEMV_MAX_PAIRS = 512    # gemv path
    a1, y1, yk1 = m.full(x, idx, w, 64)
    p1, ypre1 = m.prefix(x, idx, w, 64)
    s1 = m.suffix(x, idx, w, 64, ypre1)
    for u, v in [(a0, a1), (y0, y1), (yk0, yk1), (p0, p1), (ypre0, ypre1), (y0, s1)]:
        assert torch.allclose(u.float(), v.float(), atol=2e-4, rtol=2e-3)
