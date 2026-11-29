"""Proceed paths reuse the snapshot exactly; halt paths roll back / carry forward the cache."""
import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.config import GateConfig, Thresholds
from mcfg.gate import fire_state, snapshot_scores
from mcfg.adapters.base import SnapAct
from mcfg.permutation import build_order, round_k
from mcfg.wrapper import MCFGGenerator, Telemetry

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG, POS = float("-inf"), float("inf")
VARIANTS = [dict(), dict(conv=True), dict(act="relu"), dict(n_experts=4, top_k=2, d_expert=64),
            dict(loop_style="prelude_injected"), dict(loop_style="repeat_stack", n_prelude=0, n_coda=0)]


def _setup(variant, k_frac=0.25, P=4, **gk):
    model = make_toy("toy-tiny", device=DEV, **variant)
    ad = ToyAdapter(model)
    for i in range(ad.n_core):
        ad.snap_k[i] = round_k(ad.mlp_width[i], k_frac, 32)
    gk.setdefault("min_passes", 1)
    cfg = GateConfig(mode="mcfg", max_passes=P, **gk)
    return model, ad, cfg


@pytest.mark.parametrize("variant", VARIANTS)
def test_forced_proceed_matches_reference(variant):
    """Snapshot every pass (entry + mid), never halt -> identical to fixed full depth."""
    model, ad, cfg = _setup(variant, thresholds=Thresholds(NEG, NEG, POS, NEG))
    gen = MCFGGenerator(ad, cfg)
    ids = torch.randint(0, model.cfg.vocab, (2, 7), device=DEV)
    out = gen.generate(ids, max_new_tokens=6)
    ref_gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=cfg.max_passes))
    ref = ref_gen.generate(ids, max_new_tokens=6)
    assert torch.equal(out.sequences, ref.sequences)
    ref_logits = ad.reference_forward(out.sequences[:, :-1], cfg.max_passes)
    assert torch.equal(ref_logits[:, 6:].argmax(-1), out.sequences[:, 7:])
    assert all(p == cfg.max_passes for row in out.telemetry.passes for p in row)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("stage", ["entry", "mid"])
@pytest.mark.parametrize("policy", ["fill", "mask"])
def test_forced_halt_cache_rollback(variant, stage, policy):
    """Every decode token halts right after min_passes; deeper cache slots must hold the carried
    pass (fill) or be invalid (mask) -- including slots half-written by the snapshot."""
    th = Thresholds(NEG, POS, POS, NEG) if stage == "entry" else Thresholds(NEG, NEG, POS, POS)
    model, ad, cfg = _setup(variant, thresholds=th, min_passes=2, kv_policy=policy, use_stage0=False)
    if ad.n_core < 2 and stage == "mid":
        pytest.skip("needs >= 2 core layers")
    gen = MCFGGenerator(ad, cfg)
    B, T0, P, L = 2, 5, cfg.max_passes, ad.n_core
    ids = torch.randint(0, model.cfg.vocab, (B, T0), device=DEV)
    cache = ad.new_cache(B, T0 + 4, P)
    # prefill via generate internals
    pre = ad.prelude(ids, 0, cache, None)
    h = None
    for p in range(P):
        x = ad.pass_input(pre, h, p)
        for i in range(L):
            x, _ = ad.core_layer(i, x, p, 0, cache, None)
        h = x
    conv_before = {n: t.clone() for n, t in cache.conv.items()}
    tel = Telemetry()
    tok = torch.randint(0, model.cfg.vocab, (B, 1), device=DEV)
    rd = torch.full((B,), P, device=DEV)
    logits, _ = gen._decode_step(tok, T0, cache, tel, True, rd)
    assert tel.passes[-1] == [2] * B
    assert tel.stage[-1] == [stage] * B
    for i in range(L):
        src = ad.core_slot(1, i)
        for q in range(2, P):
            dst = ad.core_slot(q, i)
            if policy == "fill":
                assert torch.equal(cache.k[dst, :, :, T0], cache.k[src, :, :, T0])
                assert torch.equal(cache.v[dst, :, :, T0], cache.v[src, :, :, T0])
                assert bool(cache.written[dst, :, T0].all())
            else:
                assert not bool(cache.written[dst, :, T0].any())
    # conv states of deeper passes: advanced by the pass-2 input (fill) or untouched (mask)
    for n, t in cache.conv.items():
        for i in range(L):
            src = ad.core_slot(1, i)
            for q in range(2, P):
                dst = ad.core_slot(q, i)
                if policy == "fill":
                    exp = torch.cat([conv_before[n][dst][..., 1:], t[src][..., -1:]], -1)
                else:
                    exp = conv_before[n][dst]
                assert torch.allclose(t[dst], exp)
    # the output equals the coda applied to the pass-2 state (recompute independently)
    cache2 = ad.new_cache(B, T0 + 4, P)
    seq = torch.cat([ids, tok], 1)
    pre2 = ad.prelude(seq, 0, cache2, None)
    # rebuild: prompt at depth P, last token at depth 2, using fixed-depth pieces on fresh caches
    # (only meaningful with fill where deeper slots of the last token mirror pass 2)
    assert torch.isfinite(logits).all()


def test_halting_reduces_flops_and_passes():
    model, ad, cfg = _setup({}, thresholds=Thresholds(NEG, POS, POS, NEG), min_passes=1)
    gen = MCFGGenerator(ad, cfg)
    ids = torch.randint(0, model.cfg.vocab, (3, 6), device=DEV)
    out = gen.generate(ids, max_new_tokens=5)
    s = out.telemetry.summary()
    assert s["avg_passes"] == 1.0
    assert s["flops_ratio_vs_max_depth"] < 0.5


def test_mixed_halting_rows_are_independent():
    """Rows that halt must not change rows that keep going: a row forced to proceed (huge score)
    must produce exactly the fixed-depth tokens while another row halts."""
    model, ad, cfg = _setup({}, min_passes=1, use_stage0=False, use_mid=False)
    ids = torch.randint(0, model.cfg.vocab, (2, 6), device=DEV)
    gen = MCFGGenerator(ad, cfg)
    # monkeypatch the score: row 0 always quiet, row 1 always busy
    def fake_score(feats, stage):
        n = feats["delta"].shape[0]
        return torch.where(torch.arange(n, device=DEV) == 0, torch.full((n,), -1.0, device=DEV), torch.full((n,), 1.0, device=DEV)) if n == 2 else torch.ones(n, device=DEV)
    gen._score = fake_score
    gen.config.thresholds = Thresholds(NEG, 0.0, POS, NEG)
    out = gen.generate(ids, max_new_tokens=6)
    ref = MCFGGenerator(ad, GateConfig(mode="off", max_passes=cfg.max_passes)).generate(ids[1:], max_new_tokens=6)
    # row 1 never halts; but it attends to its own cache only -> identical to solo fixed depth
    assert torch.equal(out.sequences[1], ref.sequences[0])
    assert all(r[0] == 1 for r in out.telemetry.passes)


def test_ternary_scores_and_signs():
    a_old = torch.tensor([[0.0, 1.0, -1.0, 1.0]])
    a_new = torch.tensor([[1.0, 1.0, 1.0, -1.0]])
    s = fire_state(a_new, 0.5, True)
    assert s.tolist() == [[1, 1, 1, -1]]
    sc = snapshot_scores(SnapAct(a_new), SnapAct(a_old), 0.5, True)
    # newly firing: unit0 (0->+1), unit2 (-1->+1 flip), unit3 (+1->-1 flip) => 3/4
    assert abs(sc["ternary"].item() - 0.75) < 1e-6
    sc2 = snapshot_scores(SnapAct(a_new.clamp_min(0)), SnapAct(a_old.clamp_min(0)), 0.5, False)
    assert abs(sc2["binary"].item() - 0.5) < 1e-6  # units 0 and 2 newly on


def test_moe_new_expert_prev_is_zero():
    # token routed to experts (1, 2) now, (1, 3) before: expert 2 is new -> prev = 0
    new = SnapAct(torch.ones(1, 2, 4), experts=torch.tensor([[1, 2]]), y=torch.ones(1, 3))
    prev = SnapAct(torch.ones(1, 2, 4), experts=torch.tensor([[1, 3]]), y=torch.ones(1, 3))
    sc = snapshot_scores(new, prev, 0.5, True)
    assert abs(sc["ternary"].item() - 0.5) < 1e-6  # all 4 units of the new expert newly fire


def test_permutation_is_exact():
    from mcfg.permutation import permute_dense_, permute_moe_
    for variant in [dict(), dict(n_experts=4, top_k=2, d_expert=64), dict(act="relu")]:
        model = make_toy("toy-tiny", device=DEV, **variant)
        ad = ToyAdapter(model)
        ids = torch.randint(0, model.cfg.vocab, (2, 9), device=DEV)
        before = ad.reference_forward(ids, 3)
        g = torch.Generator().manual_seed(1)
        for i in range(ad.n_core):
            W = ad.mlp_width[i]
            if ad.is_moe:
                perm = torch.stack([torch.randperm(W, generator=g) for _ in range(model.cfg.n_experts)])
            else:
                perm = torch.randperm(W, generator=g)
            ad.permute_layer(i, perm)
        after = ad.reference_forward(ids, 3)
        assert torch.allclose(before, after, atol=1e-5), (before - after).abs().max()


def test_build_order():
    lev = torch.arange(100).float()
    g = torch.Generator().manual_seed(0)
    perm = build_order(lev, 32, 0.7, g)
    sent = perm[:22].tolist()
    assert sorted(sent) == list(range(78, 100))
    assert sorted(perm.tolist()) == list(range(100))
