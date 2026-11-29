"""Adapter for thinkingmachines/TML-d24-varloop-research (``inkling2_loop``, native in transformers>=5.24).

Verified structure (transformers models/inkling2_loop):
* 24 layers: prelude 0-5, loop core 6-17, coda 18-23; 20 sliding (window 1024) + 4 full layers.
* Block attention residuals every 6 layers: each layer reads ``block_states`` (one vector per finished
  block) plus the partial in-block hidden state.
* Each pass after the first restarts from the pre-loop states and receives *messages* from the previous
  pass (``message_input`` over the previous pass's last block state and output), mixed into Q/K/V/MLP
  inputs by rank-64 message gates.
* MoE MLP: 128 experts (fused gate_up [E, 2*1152, 2304], down [E, 2304, 1152]), top-8 sigmoid router,
  softcapped SwiGLU, fp32 accumulation.
* Every (pass, layer) has its own KV cache and 4 short-conv states (keys, values, post-attention,
  post-MLP); full-attention layers use dynamic short convs.

We call the model's own prelude / coda layers and attention / conv modules through a cache *shim* that
maps them onto our per-pass cache, and re-implement only the loop layer's forward (a direct transcription
of ``Inkling2Loop{Sliding,Full}LoopDecoderLayer.forward``) so the MoE can be split into snapshot + rest.

Pass state layout (tensor [b, S, 6, d]): slots 0-2 block_states (pre-loop block + up to two blocks
appended in the pass), 3 hidden, 4 previous pass's last block state, 5 previous pass's output.
"""
from __future__ import annotations

import copy
from functools import partial

import torch
import torch.nn.functional as F

from ..graphs import attention_bucket
from ..kv_carry import IndexedPassKVCache, PassKVCache
from ..mlp import MoEMLP, make_softcapped_swiglu
from ..spec import register
from .base import LoopedAdapter, SnapAct, Snapshot
from .common import check_transformers

HID, PREV_BLK, PREV_HID = 3, 4, 5


def _moe(layer, act):
    ex = layer.mlp.experts
    return MoEMLP(ex.gate_up_proj, ex.down_proj, act, gated=True)


def _decode_moe(layer, act, hidden_states):
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    _, w, idx = layer.mlp.gate(flat)
    _, y, _ = _moe(layer, act).full(flat, idx, w)
    return y.view_as(hidden_states)


class _Shim:
    """Minimal Cache interface used by inkling2_loop attention / conv modules, backed by PassKVCache."""

    def __init__(self, cache: PassKVCache, layer_idx: int, slot: int, rows, pos: int, conv_k: int, key_len=None):
        self.cache, self.layer_idx, self.slot, self.rows, self.pos, self.conv_k = cache, layer_idx, slot, rows, pos, conv_k
        self.key_len = key_len

    def graph_key(self):
        return ("shim", self.layer_idx, self.slot)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        assert layer_idx == self.layer_idx, (layer_idx, self.layer_idx)
        S = key_states.shape[2]
        self.cache.write(self.slot, self.rows, self.pos, key_states, value_states)
        end = self.key_len or self.cache.end(self.pos, S)
        K, V, _ = self.cache.read(self.slot, self.rows, end)
        if end > K.shape[2]:
            pad = (0, 0, 0, end - K.shape[2])
            K, V = F.pad(K, pad), F.pad(V, pad)
        return K, V

    def get_conv_state(self, layer_idx, state_idx=0):
        return None  # always take the update_conv_state path

    def is_recording_past(self, layer_idx):
        return False

    def update_conv_state(self, conv_states, layer_idx, state_idx=0, conv_kernel_size=None, **kwargs):
        assert layer_idx == self.layer_idx
        name = f"c{state_idx}"
        st = self.cache.conv_get(name, self.slot, self.rows).to(conv_states.dtype)
        full = torch.cat([st, conv_states], dim=-1)
        self.cache.conv_set(name, self.slot, self.rows, full[..., -self.conv_k:].float())
        return full


class InklingVarloopAdapter(LoopedAdapter):
    name = "tml-varloop"
    supported_transformers = ">=5.24"
    activation_kind = "signed"
    is_moe = True
    graph_safe = True

    def __init__(self, model):
        super().__init__()
        check_transformers(self.supported_transformers, "TML varloop (inkling2_loop)")
        self.model = model
        self.lm = model.model.language_model
        c = self.lm.config
        self.c = c
        self.start, self.end = c.loop_layer_index_start, c.loop_layer_index_end
        self.n_layers = c.num_hidden_layers
        self.n_core = self.end - self.start
        self.n_pre, self.n_coda = self.start, self.n_layers - self.end
        self.hidden_size = c.hidden_size
        self.default_passes = c.loop_num_passes
        self.max_passes = self.default_passes
        self.window = c.sliding_window_size
        self.conv_k = c.conv_kernel_size
        self.F = c.moe_intermediate_size
        self.n_experts = c.n_routed_experts
        self.top_k = c.num_experts_per_tok
        self.act = make_softcapped_swiglu(c.mlp_gate_softcap, c.mlp_up_softcap)
        # Decode uses the same capture-safe experts in both modes. Shallow copies
        # share parameters but keep the model's own forward and prefill intact.
        self.decode_layers = {}
        for l in (*range(self.start), *range(self.end, self.n_layers)):
            original = self.lm.layers[l]
            layer = copy.copy(original)
            layer._modules = original._modules.copy()
            layer.mlp = copy.copy(original.mlp)
            layer.mlp.forward = partial(_decode_moe, original, self.act)
            self.decode_layers[l] = layer
        self.sliding = [t == "hybrid_sliding" for t in c.layer_types]
        self.boundary = [l % c.n_layers_per_attn_res_block == 0 for l in range(self.n_layers)]
        for i in range(self.n_core):
            self.mlp_width[i] = self.F
            self.snap_k[i] = self.F
        L0 = self.lm.layers[0].self_attn
        self.n_kv = L0.num_key_value_heads
        self.head_dim = L0.head_dim
        full = next(l for l in range(self.n_layers) if not self.sliding[l])
        assert self.lm.layers[full].self_attn.num_key_value_heads * self.lm.layers[full].self_attn.head_dim == self.n_kv * self.head_dim

    @property
    def device(self):
        return self.model.lm_head.weight.device

    @property
    def dtype(self):
        return self.model.lm_head.weight.dtype

    # ------------------------------------------------------------------ cache
    def new_cache(self, batch, max_len, max_passes):
        self.max_passes = max_passes
        n = self.n_pre + self.n_core * max_passes + self.n_coda
        kvd = self.n_kv * self.head_dim
        conv = {"c0": kvd, "c1": kvd, "c2": self.hidden_size, "c3": self.hidden_size}
        return PassKVCache(n, batch, self.n_kv, self.head_dim, max_len, self.dtype, self.device,
                           conv_dims=conv, conv_kernel=self.conv_k + 1)

    def core_slot(self, p, i):
        return self.n_pre + p * self.n_core + i

    def _coda_slot(self, j):
        return self.n_pre + self.n_core * self.max_passes + j

    # ------------------------------------------------------------------ per-call inputs
    def _ctx(self, layer_idx, slot, cache, rows, pos, S):
        """attention mask (additive), relative distance, conv mask, position ids, shim."""
        sliding = self.sliding[layer_idx]
        if isinstance(pos, torch.Tensor):  # CUDA-graph mode: static length, no padding, no memo
            dev = self.device
            T = cache.end(pos, S)
            _, _, valid = cache.read(slot, rows, T)
            qi = (pos + torch.arange(S, device=dev)).view(S, 1)
            ki = torch.arange(T, device=dev).view(1, T)
            valid = valid | (ki == qi).any(0, keepdim=True)
            allowed = ki <= qi
            if sliding:
                allowed = allowed & (ki > qi - self.window)
            ok = (allowed.unsqueeze(0) & valid.unsqueeze(1)) | (ki == qi).unsqueeze(0)
            mask = torch.zeros(ok.shape, dtype=self.dtype, device=dev).masked_fill(~ok, torch.finfo(self.dtype).min)
            return dict(attention_mask=mask.unsqueeze(1), relative_distance=qi - ki, conv_mask=None,
                        position_ids=(pos + torch.arange(S, device=dev)).unsqueeze(0),
                        cache=_Shim(cache, layer_idx, slot, rows, pos, self.conv_k))
        key = (pos, S, sliding, None if rows is None else tuple(rows.tolist()))
        memo = cache.__dict__.setdefault("_ctx_memo", {})
        if cache.uniform:
            hit = memo.get(key)
            if hit is not None:
                d = dict(hit)
                d["cache"] = _Shim(cache, layer_idx, slot, rows, pos, self.conv_k, d["attention_mask"].shape[-1])
                return d
        dev = self.device
        T = pos + S
        pad = cache.pad_rows(rows, 0, T)
        if cache.uniform:
            valid = ~pad
        else:
            _, _, written = cache.read(slot, rows, T)
            valid = written.clone()
            valid[:, pos:pos + S] = True
            valid &= ~pad
        qi = torch.arange(pos, pos + S, device=dev).view(S, 1)
        ki = torch.arange(T, device=dev).view(1, T)
        allowed = ki <= qi
        if self.sliding[layer_idx]:
            allowed = allowed & (ki > qi - self.window)
        ok = (allowed.unsqueeze(0) & valid.unsqueeze(1)) | (ki == qi).unsqueeze(0)
        mask = torch.zeros(ok.shape, dtype=self.dtype, device=dev).masked_fill(~ok, torch.finfo(self.dtype).min)
        cur_pad = pad[:, pos:pos + S]
        conv_mask = (~cur_pad) if bool(cur_pad.any()) else None
        relative_distance = qi - ki
        if (S == 1 and cache.batch == 1 and rows is None and cache.uniform and not cache.has_pad
                and not isinstance(cache, IndexedPassKVCache) and dev.type == "cuda"):
            # bf16 attention reductions depend on key length, even for masked zeros.
            # Match replay's key width without increasing the eager cache allocation.
            extra = attention_bucket(T, cache.max_len) - T
            if extra:
                mask = F.pad(mask, (0, extra), value=torch.finfo(self.dtype).min)
                relative_distance = F.pad(relative_distance, (0, extra), value=-1)
        d = dict(attention_mask=mask.unsqueeze(1), relative_distance=relative_distance, conv_mask=conv_mask,
                 position_ids=torch.arange(pos, pos + S, device=dev).unsqueeze(0))
        if cache.uniform:
            if len(memo) > 64:
                memo.clear()
            memo[key] = d
        d = dict(d)
        d["cache"] = _Shim(cache, layer_idx, slot, rows, pos, self.conv_k, mask.shape[-1])
        return d

    def _nb(self, layer_idx):
        """Number of block states present when loop layer ``layer_idx`` runs."""
        return 1 + sum(1 for l in range(self.start, layer_idx) if self.boundary[l])

    # ------------------------------------------------------------------ prelude / coda (model's own layers)
    def _plain_layers(self, idxs, hidden, block_states, slot_of, cache, rows, pos):
        S = hidden.shape[1]
        for l in idxs:
            layer = self.decode_layers[l] if S == 1 and hidden.shape[0] == 1 and hidden.is_cuda else self.lm.layers[l]
            ctx = self._ctx(l, slot_of(l), cache, rows, pos, S)
            new = layer(hidden, block_states, attention_mask=ctx["attention_mask"],
                        relative_distance=ctx["relative_distance"], conv_mask=ctx["conv_mask"],
                        cache=ctx["cache"], position_ids=ctx["position_ids"])
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new
        return hidden, block_states

    def prelude(self, ids, pos, cache, rows):
        e = self.lm.embed_tokens(ids)
        bs = e.new_zeros(*e.shape[:-1], 0, e.shape[-1])
        h, bs = self._plain_layers(range(0, self.start), e, bs, lambda l: l, cache, rows, pos)
        assert bs.shape[-2] == 1, "expected exactly one pre-loop block"
        b, S, d = h.shape
        x = h.new_zeros(b, S, 6, d)
        x[:, :, 0] = bs[:, :, 0]
        x[:, :, HID] = h
        return x

    def init_state(self, pre):
        return None

    def pass_input(self, pre, h_prev, p):
        x = pre.clone()
        if p > 0:
            nb_full = self._nb(self.end)
            x[:, :, PREV_BLK] = h_prev[:, :, nb_full - 1]  # last block appended by the previous pass
            x[:, :, PREV_HID] = h_prev[:, :, HID]
        return x

    def state_vec(self, h):
        return h[:, :, HID]

    def coda(self, h, pre, pos, cache, rows):
        nb = self._nb(self.end)
        bs = h[:, :, :nb]
        hid = h[:, :, HID]
        hid, bs = self._plain_layers(range(self.end, self.n_layers), hid, bs, lambda l: self._coda_slot(l - self.end),
                                     cache, rows, pos)
        out = self.lm.final_input(bs, hid)[0]
        out = self.lm.norm(out).to(self.dtype)
        return self.model.logit_softcap(self.model.lm_head(out).float())

    # ------------------------------------------------------------------ loop layer (transcribed forward)
    def _loop_attn(self, i, x, p, pos, cache, rows):
        l = self.start + i
        layer = self.lm.layers[l]
        nb = self._nb(l)
        bs, hid = x[:, :, :nb], x[:, :, HID]
        S = hid.shape[1]
        dtype = hid.dtype
        msgs = None
        if p > 0:
            msgs = self.lm.message_input(x[:, :, PREV_BLK:PREV_BLK + 1], x[:, :, PREV_HID], i)
        ctx = self._ctx(l, self.core_slot(p, i), cache, rows, pos, S)
        kw = dict(attention_mask=ctx["attention_mask"], relative_distance=ctx["relative_distance"],
                  conv_mask=ctx["conv_mask"], cache=ctx["cache"], cache_offset=0, position_ids=ctx["position_ids"])
        block_residual = hid
        if self.sliding[l]:
            h2 = layer.attention_input(bs, hid)[0]
            if msgs is None:
                q = k = v = layer.input_layernorm(h2)
            else:
                qm, km, vm, _ = msgs.unbind(-2)
                q = layer.input_layernorm(layer.q_message_gate(h2, qm))
                k = layer.input_layernorm(layer.k_message_gate(h2, km))
                v = layer.input_layernorm(layer.v_message_gate(h2, vm))
            a, _ = layer.self_attn(hidden_states=q.to(dtype), key_hidden_states=k.to(dtype),
                                   value_hidden_states=v.to(dtype), **kw)
        else:
            q, k, v = layer.attention_input(bs, hid)
            if msgs is not None:
                qm, km, vm, _ = msgs.unbind(-2)
                q, k, v = layer.q_message_gate(q, qm), layer.k_message_gate(k, km), layer.v_message_gate(v, vm)
            a, _ = layer.self_attn(hidden_states=layer.q_input_layernorm(q).to(dtype),
                                   key_hidden_states=layer.k_input_layernorm(k).to(dtype),
                                   value_hidden_states=layer.v_input_layernorm(v).to(dtype), **kw)
        a = layer.post_attention_convolution(a, cache=ctx["cache"], conv_mask=ctx["conv_mask"], cache_offset=0)
        residual = hs = a.float()
        if self.boundary[l]:
            bs2 = torch.cat([bs, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = hs = block_residual.float() + hs
            bs2 = bs
        hs = layer.mlp_input(bs2, hs)[0]
        if msgs is not None:
            hs = layer.mlp_message_gate(hs, msgs.unbind(-2)[3])
        u = layer.post_attention_layernorm(hs).to(dtype)
        return dict(layer=layer, x=x, bs2=bs2, residual=residual, u=u, ctx=ctx, dtype=dtype, S=S)

    def _route(self, layer, flat):
        logits, w, idx = layer.mlp.gate(flat)
        scores = layer.mlp.gate.score_fn(logits.float())
        return idx, w, scores

    def _loop_finish(self, st, y_flat):
        layer, x, ctx = st["layer"], st["x"], st["ctx"]
        if "_rows" in st:  # rows were dropped after the snapshot: re-target the cache shim + conv mask
            old = ctx["cache"]
            rows = st["_rows"]
            pad = old.cache.pad_rows(rows, old.pos, old.pos + st["S"])
            ctx = dict(ctx, cache=_Shim(old.cache, old.layer_idx, old.slot, rows, old.pos, old.conv_k),
                       conv_mask=(~pad) if bool(pad.any()) else None)
        b, S = x.shape[0], st["S"]
        y = y_flat.view(b, S, -1)
        y = layer.post_mlp_convolution(y, cache=ctx["cache"], conv_mask=ctx["conv_mask"], cache_offset=0)
        out = (st["residual"] + y).to(st["dtype"])
        new = x.clone()
        nb2 = st["bs2"].shape[-2]
        new[:, :, :nb2] = st["bs2"]
        new[:, :, HID] = out
        return new

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        st = self._loop_attn(i, x, p, pos, cache, rows)
        flat = st["u"].reshape(-1, st["u"].shape[-1])
        idx, w, scores = self._route(st["layer"], flat)
        k = self.snap_k[i] if capture else 0
        a, y, yk = _moe(st["layer"], self.act).full(flat, idx, w, k)
        snap = SnapAct(a, yk, idx, scores, w) if capture else None
        return self._loop_finish(st, y), snap

    def core_layer_snapshot(self, i, x, p, pos, cache, rows):
        st = self._loop_attn(i, x, p, pos, cache, rows)
        flat = st["u"].reshape(-1, st["u"].shape[-1])
        idx, w, scores = self._route(st["layer"], flat)
        k = self.snap_k[i]
        a, y = _moe(st["layer"], self.act).prefix(flat, idx, w, k)
        st.update(flat=flat, idx=idx, w=w, y=y)
        return Snapshot(i, SnapAct(a, y.to(flat.dtype), idx, scores, w), st)

    def core_layer_finish(self, snap):
        st = snap.resume
        y = _moe(st["layer"], self.act).suffix(st["flat"], st["idx"], st["w"], self.snap_k[snap.layer], st["y"])
        return self._loop_finish(st, y)

    def select_pre(self, pre, rows):
        return pre.index_select(0, rows)

    # ------------------------------------------------------------------ stage 0: message lookahead
    @torch.no_grad()
    def stage0_features(self, pre, h, h_prev, p):
        """Relative change of the messages the next pass would receive (all 12 loop layers), computed
        from pass outputs only: no attention, no MoE."""
        nb_full = self._nb(self.end)

        def msgs(state):
            blk, hid = state[:, :, nb_full - 1:nb_full], state[:, :, HID]
            return torch.stack([self.lm.message_input(blk, hid, i) for i in range(self.n_core)], dim=2).float()

        m1, m0 = msgs(h), msgs(h_prev)
        d = (m1 - m0).flatten(2).norm(dim=-1) / (m0.flatten(2).norm(dim=-1) + 1e-6)
        return {"msg": d.reshape(-1)}

    @torch.no_grad()
    def reference_forward(self, ids, num_passes):
        old = self.c.loop_num_passes
        self.c.loop_num_passes = num_passes
        try:
            return self.model(input_ids=ids, use_cache=False).logits.float()
        finally:
            self.c.loop_num_passes = old

    @torch.no_grad()
    def reference_decode(self, ids, num_passes):
        """The model's own token-by-token decode with its own cache (bf16 noise-floor reference)."""
        old = self.c.loop_num_passes
        self.c.loop_num_passes = num_passes
        try:
            cache, out = None, []
            for t in range(ids.shape[1]):
                o = self.model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
                cache = o.cache
                out.append(o.logits[:, -1].float())
            return torch.stack(out, 1)
        finally:
            self.c.loop_num_passes = old

    # ------------------------------------------------------------------ cost model
    def layer_cost(self, ctx_len):
        d, H = self.hidden_size, self.lm.layers[0].self_attn.num_heads
        hd, kvd = self.head_dim, self.n_kv * self.head_dim
        attn = 2 * d * (H * hd + 2 * kvd) + 2 * d * H * hd * 2 + 4 * H * hd * min(ctx_len, self.window)
        mlp = 2 * d * self.n_experts + self.top_k * 2 * d * self.F * 3
        return {"attn": float(attn), "mlp": float(mlp)}

    def prelude_coda_cost(self, ctx_len):
        lc = self.layer_cost(ctx_len)
        return (self.n_pre + self.n_coda) * (lc["attn"] + lc["mlp"]) + 2.0 * self.hidden_size * self.c.unpadded_vocab_size

    def coda_cost(self, ctx_len):
        lc = self.layer_cost(ctx_len)
        return self.n_coda * (lc["attn"] + lc["mlp"]) + 2.0 * self.hidden_size * self.c.unpadded_vocab_size

    def permute_layer(self, i, perm):
        from ..permutation import permute_moe_
        ex = self.lm.layers[self.start + i].mlp.experts
        permute_moe_(ex.gate_up_proj.data, ex.down_proj.data, perm, gated=True)


@register("inkling2_loop")
def _make(model):
    return InklingVarloopAdapter(model)
