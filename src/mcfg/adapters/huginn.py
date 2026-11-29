"""Adapter for tomg-group-umd/huginn-0125 (model_type ``huginn_raven``; remote code, transformers<4.56).

Verified structure: 2 prelude / 4 core / 2 coda SandwichBlocks; step input =
adapter(cat(state, prelude_embeds)); random truncated-normal initial state; ln_f applied to the
recurrent output before the coda and again after it; fused gated-SiLU MLP (fc -> [gate | up], proj).

Our initial state is the same distribution as Huginn's, but drawn deterministically per position
(seeded), so the wrapper and the reference forward see identical states.
"""
from __future__ import annotations

import torch

from ..mlp import DenseMLP, act_swiglu
from ..kv_carry import PassKVCache
from ..spec import register
from .base import LoopedAdapter, SnapAct, Snapshot
from .common import cached_attention, check_transformers, dense_layer_cost


class HuginnAdapter(LoopedAdapter):
    name = "huginn"
    supported_transformers = "<4.56"
    activation_kind = "signed"
    graph_safe = True

    def __init__(self, model, seed: int = 0):
        super().__init__()
        check_transformers(self.supported_transformers, "Huginn (remote code)")
        self.model = model
        c = model.config
        self.c = c
        T = model.transformer
        self.T = T
        self.n_pre, self.n_core, self.n_coda = c.n_layers_in_prelude, c.n_layers_in_recurrent_block, c.n_layers_in_coda
        self.hidden_size = c.n_embd
        self.n_heads, self.n_kv = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = c.n_embd // c.num_attention_heads
        self.F = c.intermediate_size
        self.default_passes = c.mean_recurrence
        self.max_passes = self.default_passes
        self.emb_scale = float(model.emb_scale)
        self.seed = seed
        for i in range(self.n_core):
            self.mlp_width[i] = self.F
            self.snap_k[i] = self.F
        from importlib import import_module
        self._rot = import_module(type(model).__module__).apply_rotary_emb_complex_like

    @property
    def device(self):
        return self.model.lm_head.weight.device

    @property
    def dtype(self):
        return self.model.lm_head.weight.dtype

    # ------------------------------------------------------------------ cache
    def new_cache(self, batch, max_len, max_passes):
        self.max_passes = max_passes
        self._state_table(max_len)
        n = self.n_pre + self.n_core * max_passes + self.n_coda
        return PassKVCache(n, batch, self.n_kv, self.head_dim, max_len, self.dtype, self.device)

    def core_slot(self, p, i):
        return self.n_pre + p * self.n_core + i

    def _coda_slot(self, j):
        return self.n_pre + self.n_core * self.max_passes + j

    # ------------------------------------------------------------------ block pieces
    def _attn(self, blk, x, pos, kv):
        a = blk.attn
        B, S, E = x.shape
        q, k, v = a.Wqkv(x).split(a.chunks, dim=2)
        q = q.view(B, S, self.n_heads, self.head_dim)
        k = k.view(B, S, self.n_kv, self.head_dim)
        v = v.view(B, S, self.n_kv, self.head_dim)
        if self.c.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
        freqs = self.model.freqs_cis.index_select(1, pos + torch.arange(S, device=x.device))
        q, k = self._rot(q, k, freqs_cis=freqs)
        o = cached_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), kv, pos)
        return a.proj(o.transpose(1, 2).reshape(B, S, E))

    def _mlp(self, blk) -> DenseMLP:
        w = blk.mlp.fc.weight
        return DenseMLP(w[: self.F], w[self.F:], blk.mlp.proj.weight, act_swiglu)

    def _block(self, blk, x, pos, kv, k_capture=0):
        x = blk.norm_2(self._attn(blk, blk.norm_1(x), pos, kv) + x)
        u = blk.norm_3(x)
        a, y = self._mlp(blk).full(u)
        snap = None
        if k_capture:
            m = self._mlp(blk)
            ak = a[..., :k_capture].reshape(-1, k_capture)
            snap = SnapAct(ak, torch.nn.functional.linear(ak, m.down[:, :k_capture]))
        return blk.norm_4(y + x), snap

    # ------------------------------------------------------------------ protocol
    def _state_table(self, n):
        """Initial states for positions 0..n-1: Huginn's truncated-normal init, seeded per position."""
        tab = getattr(self, "_s0_tab", None)
        if tab is None or tab.shape[0] < n:
            d = self.hidden_size
            std = self.c.init_values["std"]
            n2 = max(n, 1024 if tab is None else 2 * tab.shape[0])
            out = torch.empty(n2, d, dtype=torch.float32, device=self.device)
            for s in range(n2):
                g = torch.Generator(device=self.device).manual_seed(self.seed * 1_000_003 + s)
                row = torch.empty(1, d, device=self.device)
                torch.nn.init.trunc_normal_(row, mean=0.0, std=std, a=-3 * std, b=3 * std, generator=g)
                out[s] = row[0]
            self._s0_tab = tab = (out * self.emb_scale).to(self.dtype)
        return tab

    def _init_states(self, B, pos, S):
        if isinstance(pos, torch.Tensor):
            tab = self._s0_tab
        else:
            tab = self._state_table(pos + S)
        ix = pos + torch.arange(S, device=self.device)
        return tab.index_select(0, ix).unsqueeze(0).expand(B, -1, -1)

    def prelude(self, ids, pos, cache, rows):
        e = self.T.wte(ids) * self.emb_scale
        for j, blk in enumerate(self.T.prelude):
            e, _ = self._block(blk, e, pos, (cache, j, rows))
        return {"e": e, "s0": self._init_states(ids.shape[0], pos, ids.shape[1])}

    def init_state(self, pre):
        return pre["s0"]

    def pass_input(self, pre, h_prev, p):
        s = pre["s0"] if p == 0 else h_prev
        return self.T.adapter(torch.cat([s, pre["e"]], dim=-1))

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        return self._block(self.T.core_block[i], x, pos, (cache, self.core_slot(p, i), rows),
                           self.snap_k[i] if capture else 0)

    def core_layer_snapshot(self, i, x, p, pos, cache, rows):
        blk = self.T.core_block[i]
        kv = (cache, self.core_slot(p, i), rows)
        x = blk.norm_2(self._attn(blk, blk.norm_1(x), pos, kv) + x)
        u = blk.norm_3(x)
        k = self.snap_k[i]
        a, y = self._mlp(blk).prefix(u.reshape(-1, u.shape[-1]), k)
        return Snapshot(i, SnapAct(a, y), {"x": x, "u": u.reshape(-1, u.shape[-1]), "y": y})

    def core_layer_finish(self, snap):
        blk = self.T.core_block[snap.layer]
        r = snap.resume
        y = self._mlp(blk).suffix(r["u"], self.snap_k[snap.layer], r["y"])
        return blk.norm_4(y.view_as(r["x"]) + r["x"])

    def coda(self, h, pre, pos, cache, rows):
        x = self.T.ln_f(h)
        for j, blk in enumerate(self.T.coda):
            x, _ = self._block(blk, x, pos, (cache, self._coda_slot(j), rows))
        return self.model.lm_head(self.T.ln_f(x)).float()

    @torch.no_grad()
    def reference_forward(self, ids, num_passes):
        s0 = self._init_states(ids.shape[0], 0, ids.shape[1])
        return self.model(ids, input_states=s0, num_steps=(num_passes, 0)).logits.float()

    def select_pre(self, pre, rows):
        return {k: v.index_select(0, rows) for k, v in pre.items()}

    def layer_cost(self, ctx_len):
        return dense_layer_cost(self.hidden_size, self.n_heads, self.n_kv, self.head_dim, self.F, True, ctx_len)

    def coda_cost(self, ctx_len):
        lc = self.layer_cost(ctx_len)
        return self.n_coda * (lc["attn"] + lc["mlp"]) + 2.0 * self.hidden_size * self.c.vocab_size

    def permute_layer(self, i, perm):
        from ..permutation import permute_fused_
        blk = self.T.core_block[i]
        permute_fused_(blk.mlp.fc.weight.data, blk.mlp.proj.weight.data, perm, self.F)


@register("huginn_raven")
def _make(model):
    return HuginnAdapter(model)
