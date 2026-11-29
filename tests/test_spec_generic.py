"""Auto-detection, LoopSpec / GenericAdapter, the on-wrap equivalence check, and error codes."""
import pytest
import torch

import mcfg
from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.api import teacher_forced_logits
from mcfg.config import GateConfig, Thresholds
from mcfg.errors import MCFGError
from mcfg.spec import GenericAdapter, LoopSpec, resolve_adapter

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG, POS = float("-inf"), float("inf")


def toy_spec(model, step_fn=None, style=None):
    """Describe a toy model with a LoopSpec, the way an agent would for an unknown model."""
    c = model.cfg
    n_pre, n_coda = c.n_prelude, c.n_coda

    def embed_prelude(ids, pos, kv):
        e = model.embed(ids)
        for j, blk in enumerate(model.prelude):
            e, _ = blk(e, pos, kv(j))
        return e

    def make_layer(blk):
        return lambda x, pos, kv, k: blk(x, pos, kv, k_capture=k)

    def coda_head(h, pre, pos, kv):
        for j, blk in enumerate(model.coda):
            h, _ = blk(h, pos, kv(j))
        return model.head(model.norm_f(h))

    style = style or c.loop_style
    spec = LoopSpec(
        name="toy-as-spec", loop_style=style, hidden_size=c.d_model, n_kv_heads=c.n_kv_heads,
        head_dim=c.d_model // c.n_heads, n_prelude_slots=n_pre, n_coda_slots=n_coda,
        default_passes=c.default_passes, embed_prelude=embed_prelude,
        core_layers=[make_layer(b) for b in model.core], coda_head=coda_head,
        inject=getattr(model, "inject", None),
        message_fn=(lambda pre, h: model.pass_input(pre, h, 1)) if c.loop_style == "restart_with_messages" else None,
        step_fn=step_fn, mlp_width={i: c.d_ff for i in range(c.n_core)},
        permute_fn=lambda i, perm: ToyAdapter(model).permute_layer(i, perm),
        reference_forward=lambda ids, P: model(ids, P), device=DEV,
    )
    return spec


@pytest.mark.parametrize("style", ["repeat_stack", "prelude_injected", "restart_with_messages"])
def test_generic_adapter_matches_builtin(style):
    model = make_toy("toy-tiny", device=DEV, loop_style=style)
    gen_b = mcfg.wrap(model, config=GateConfig(mode="off", max_passes=3))
    gen_g = mcfg.wrap(model, spec=toy_spec(model), config=GateConfig(mode="off", max_passes=3))
    assert isinstance(gen_g.adapter, GenericAdapter) and isinstance(gen_b.adapter, ToyAdapter)
    ids = torch.randint(0, model.cfg.vocab, (2, 9), device=DEV)
    a, _ = teacher_forced_logits(gen_b, ids)
    b, _ = teacher_forced_logits(gen_g, ids)
    assert torch.allclose(a, b, atol=1e-5)


def test_generic_adapter_gates_with_whole_layer_snapshot():
    model = make_toy("toy-tiny", device=DEV)
    ad = GenericAdapter(toy_spec(model))
    for i in range(ad.n_core):
        ad.snap_k[i] = 64
    # forced proceed: identical to fixed depth
    g1 = mcfg.MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, thresholds=Thresholds(NEG, NEG, POS, NEG)))
    g0 = mcfg.MCFGGenerator(ad, GateConfig(mode="off", max_passes=4))
    ids = torch.randint(0, model.cfg.vocab, (2, 6), device=DEV)
    assert torch.equal(g1.generate(ids, max_new_tokens=6).sequences, g0.generate(ids, max_new_tokens=6).sequences)
    # forced halt works through the generic path too
    g2 = mcfg.MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1, thresholds=Thresholds(NEG, POS, POS, NEG)))
    out = g2.generate(ids, max_new_tokens=5)
    assert out.telemetry.summary()["avg_passes"] == 1.0


def test_wrong_step_fn_is_rejected():
    model = make_toy("toy-tiny", device=DEV, loop_style="prelude_injected")
    bad = toy_spec(model, step_fn=lambda pre, h, p: pre if p == 0 else 0.5 * h, style="custom")
    with pytest.raises(MCFGError) as e:
        mcfg.wrap(model, spec=bad)
    assert e.value.code == "EQUIVALENCE_MISMATCH"


def test_missing_spec_fields_reported():
    with pytest.raises(MCFGError) as e:
        GenericAdapter(LoopSpec(loop_style="custom"))
    assert e.value.code == "AUTODETECT_FAILED"
    assert "step_fn" in e.value.detail and "core_layers" in e.value.detail


def test_non_looped_model_refused():
    from transformers import LlamaConfig, LlamaForCausalLM
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=2))
    with pytest.raises(MCFGError) as e:
        resolve_adapter(m)
    assert e.value.code == "NOT_LOOPED"


def test_unknown_looped_model_needs_spec():
    class Cfg:
        model_type = "some_new_looped_lm"
        def to_dict(self):
            return {"model_type": self.model_type, "num_passes": 4}

    class M(torch.nn.Module):
        config = Cfg()

    with pytest.raises(MCFGError) as e:
        resolve_adapter(M())
    assert e.value.code == "AUTODETECT_FAILED"


def test_error_dict_is_machine_readable():
    err = MCFGError("NOT_LOOPED", "x")
    d = err.to_dict()
    assert d["error"] == "NOT_LOOPED" and d["hint"]
