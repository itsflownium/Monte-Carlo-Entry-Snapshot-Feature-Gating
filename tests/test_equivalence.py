"""Wrapper at fixed depth with gating OFF must reproduce the model's own full-sequence forward."""
import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.config import GateConfig
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"
STYLES = ["repeat_stack", "prelude_injected", "restart_with_messages"]


def _teacher_forced_logits(gen: MCFGGenerator, ids: torch.Tensor):
    """Feed ids one token at a time through the wrapper's decode loop; return logits per position."""
    ad, cfg = gen.adapter, gen.config
    B, T = ids.shape
    cache = ad.new_cache(B, T + 1, cfg.max_passes)
    from mcfg.wrapper import Telemetry
    tel = Telemetry()
    # prefill first token at full depth through the generic path
    out = []
    pre = ad.prelude(ids[:, :1], 0, cache, None)
    h = None
    for p in range(cfg.max_passes):
        x = ad.pass_input(pre, h, p)
        for i in range(ad.n_core):
            x, _ = ad.core_layer(i, x, p, 0, cache, None)
        h = x
    out.append(ad.coda(h, pre, 0, cache, None)[:, -1])
    rd = torch.full((B,), cfg.max_passes, device=ids.device)
    for t in range(1, T):
        lg, rd = gen._decode_step(ids[:, t:t + 1], t, cache, tel, True, rd)
        out.append(lg)
    return torch.stack(out, dim=1)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("variant", [dict(), dict(conv=True), dict(act="relu"), dict(n_experts=4, top_k=2, d_expert=64)])
@pytest.mark.parametrize("passes", [1, 3])
def test_fixed_depth_matches_reference(style, variant, passes):
    torch.manual_seed(0)
    model = make_toy("toy-tiny", loop_style=style, device=DEV, dtype=torch.float32, **variant)
    ad = ToyAdapter(model)
    gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=passes))
    ids = torch.randint(0, model.cfg.vocab, (2, 12), device=DEV)
    ref = ad.reference_forward(ids, passes)
    got = _teacher_forced_logits(gen, ids)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), (got - ref).abs().max().item()


def test_prefill_then_generate_matches_reference_greedy():
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=3))
    ids = torch.randint(0, model.cfg.vocab, (2, 8), device=DEV)
    out = gen.generate(ids, max_new_tokens=6)
    seq = out.sequences
    # every generated token must be the argmax of the reference forward on the prefix
    ref = ad.reference_forward(seq[:, :-1], 3)
    pred = ref[:, 7:].argmax(-1)
    assert torch.equal(pred, seq[:, 8:])


def test_left_padding_is_exact():
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=2))
    a = torch.randint(1, model.cfg.vocab, (1, 6), device=DEV)
    b = torch.randint(1, model.cfg.vocab, (1, 9), device=DEV)
    padded = torch.cat([torch.cat([torch.zeros(1, 3, dtype=a.dtype, device=DEV), a], 1), b], 0)
    mask = torch.ones_like(padded)
    mask[0, :3] = 0
    out = gen.generate(padded, max_new_tokens=5, attention_mask=mask)
    solo = gen.generate(a, max_new_tokens=5)
    assert torch.equal(out.sequences[0, 9:], solo.sequences[0, 6:])
