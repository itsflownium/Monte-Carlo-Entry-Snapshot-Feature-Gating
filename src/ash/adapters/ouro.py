"""Adapter for ByteDance/Ouro-1.4B-Thinking and Ouro-2.6B-Thinking (model_type ``ouro``; remote code,
transformers<4.56).

Verified structure: the whole stack (24 / 48 sandwich-norm layers) is looped ``total_ut_steps`` times;
the final RMSNorm is applied after every step and its output feeds the next step; a separate KV slot
per (step, layer); SwiGLU MLP with separate gate/up/down; a learned exit gate Linear(hidden, 1) whose
sigmoid is the model's own per-step exit probability (used as a stage-0 / hybrid feature and as a
baseline that really stops computing).
"""
from __future__ import annotations

import torch

from ..kv_carry import PassKVCache
from ..mlp import DenseMLP, act_swiglu
from ..spec import register
from .base import LoopedAdapter, SnapAct, Snapshot
from .common import cached_attention, check_transformers, dense_layer_cost


class OuroAdapter(LoopedAdapter):
    name = "ouro"
    supported_transformers = "<4.56"
    activation_kind = "signed"
    graph_safe = True

    def __init__(self, model):
        super().__init__()
        check_transformers(self.supported_transformers, "Ouro (remote code)")
        self.model = model
        self.M = model.model
        c = model.config
        self.c = c
        self.n_core = c.num_hidden_layers
        self.hidden_size = c.hidden_size
        self.n_heads, self.n_kv = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.F = c.intermediate_size
        self.default_passes = getattr(c, "total_ut_steps", 4)
        self.max_passes = self.default_passes
        for i in range(self.n_core):
            self.mlp_width[i] = self.F
            self.snap_k[i] = self.F
        from importlib import import_module
        self._rope = import_module(type(model).__module__).apply_rotary_pos_emb

    @property
    def device(self):
        return self.model.lm_head.weight.device

    @property
    def dtype(self):
        return self.model.lm_head.weight.dtype

    def new_cache(self, batch, max_len, max_passes):
        self.max_passes = max_passes
        return PassKVCache(self.n_core * max_passes, batch, self.n_kv, self.head_dim, max_len, self.dtype, self.device)

    def core_slot(self, p, i):
        return p * self.n_core + i

    # ------------------------------------------------------------------ layer pieces
    def _rope_cs(self, x, pos, S):
        pid = (pos + torch.arange(S, device=x.device)).unsqueeze(0).expand(x.shape[0], -1)
        return self.M.rotary_emb(x, pid)

    def _attn_part(self, layer, x, pos, kv):
        B, S, _ = x.shape
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(B, S, -1, self.head_dim).transpose(1, 2)
        k = a.k_proj(h).view(B, S, -1, self.head_dim).transpose(1, 2)
        v = a.v_proj(h).view(B, S, -1, self.head_dim).transpose(1, 2)
        cos, sin = self._rope_cs(x, pos, S)
        q, k = self._rope(q, k, cos, sin)
        o = cached_attention(q, k, v, kv, pos, scale=a.scaling)
        o = a.o_proj(o.transpose(1, 2).reshape(B, S, -1))
        return x + layer.input_layernorm_2(o)

    def _mlp(self, layer) -> DenseMLP:
        m = layer.mlp
        return DenseMLP(m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight, act_swiglu)

    def _end(self, i, x):
        return self.M.norm(x) if i == self.n_core - 1 else x

    def _layer(self, i, x, pos, kv, k_capture=0):
        layer = self.M.layers[i]
        x = self._attn_part(layer, x, pos, kv)
        u = layer.post_attention_layernorm(x)
        m = self._mlp(layer)
        a, y = m.full(u)
        snap = None
        if k_capture:
            ak = a[..., :k_capture].reshape(-1, k_capture)
            snap = SnapAct(ak, torch.nn.functional.linear(ak, m.down[:, :k_capture]))
        return self._end(i, x + layer.post_attention_layernorm_2(y)), snap

    # ------------------------------------------------------------------ protocol
    def prelude(self, ids, pos, cache, rows):
        return self.M.embed_tokens(ids)

    def init_state(self, pre):
        return None

    def pass_input(self, pre, h_prev, p):
        return pre if p == 0 else h_prev

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        return self._layer(i, x, pos, (cache, self.core_slot(p, i), rows), self.snap_k[i] if capture else 0)

    def core_layer_snapshot(self, i, x, p, pos, cache, rows):
        layer = self.M.layers[i]
        x = self._attn_part(layer, x, pos, (cache, self.core_slot(p, i), rows))
        u = layer.post_attention_layernorm(x).reshape(-1, x.shape[-1])
        a, y = self._mlp(layer).prefix(u, self.snap_k[i])
        return Snapshot(i, SnapAct(a, y), {"x": x, "u": u, "y": y})

    def core_layer_finish(self, snap):
        i, r = snap.layer, snap.resume
        layer = self.M.layers[i]
        y = self._mlp(layer).suffix(r["u"], self.snap_k[i], r["y"])
        return self._end(i, r["x"] + layer.post_attention_layernorm_2(y.view_as(r["x"])))

    def coda(self, h, pre, pos, cache, rows):
        return self.model.lm_head(h).float()

    def stage0_features(self, pre, h, h_prev, p):
        lam = torch.sigmoid(self.M.early_exit_gate(h).float()).reshape(-1)
        return {"ouro_exit": 1.0 - lam}

    @torch.no_grad()
    def reference_forward(self, ids, num_passes):
        old = self.M.total_ut_steps
        self.M.total_ut_steps = num_passes
        try:
            return self.model(ids, use_cache=False, exit_at_step=num_passes - 1).logits.float()
        finally:
            self.M.total_ut_steps = old

    def layer_cost(self, ctx_len):
        return dense_layer_cost(self.hidden_size, self.n_heads, self.n_kv, self.head_dim, self.F, True, ctx_len)

    def prelude_coda_cost(self, ctx_len):
        return 2.0 * self.hidden_size * self.c.vocab_size

    def coda_cost(self, ctx_len):
        return 2.0 * self.hidden_size * self.c.vocab_size  # Ouro's "coda" is the LM head (+ final norm)

    def permute_layer(self, i, perm):
        from ..permutation import permute_dense_
        m = self.M.layers[i].mlp
        permute_dense_(m.gate_proj.weight.data, m.up_proj.weight.data, m.down_proj.weight.data, perm)


@register("ouro")
def _make(model):
    return OuroAdapter(model)
