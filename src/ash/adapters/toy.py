"""A small configurable looped transformer + its adapter (test bench for the wrapper).

Covers every structural feature the real targets have:
* loop styles: ``repeat_stack`` (Ouro), ``prelude_injected`` (Huginn), ``restart_with_messages`` (TML)
* dense SwiGLU / ReLU MLPs, or stacked-expert MoE with a router (TML-style fused gate_up)
* separate KV cache per (pass, layer), optional short causal conv with per-pass state (TML)
* GQA attention with RoPE
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kv_carry import PassKVCache
from ..mlp import DenseMLP, MoEMLP, act_relu, act_swiglu
from .base import LoopedAdapter, SnapAct, Snapshot


@dataclass
class ToyConfig:
    vocab: int = 512
    d_model: int = 64
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 256
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    act: str = "swiglu"            # swiglu | relu
    n_experts: int = 0             # 0 = dense
    top_k: int = 2
    d_expert: int = 64
    loop_style: str = "restart_with_messages"
    conv: bool = False
    conv_kernel: int = 4
    default_passes: int = 4
    rope_theta: float = 10000.0
    max_len: int = 512

    @classmethod
    def preset(cls, name: str, **kw) -> "ToyConfig":
        base = {
            "toy-tiny": dict(),
            "toy-small": dict(d_model=256, n_heads=4, n_kv_heads=4, d_ff=1024, vocab=1024),
            "toy-moe": dict(d_model=256, n_heads=4, n_kv_heads=2, n_experts=8, top_k=2, d_expert=256, vocab=1024),
        }[name]
        base.update(kw)
        return cls(**base)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def rope(x, pos0, theta):
    """x: [b, H, S, D] at positions pos0..pos0+S-1."""
    D = x.shape[-1]
    S = x.shape[2]
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    t = (pos0 + torch.arange(S, device=x.device)).to(torch.float32)
    ang = torch.outer(t, inv)  # [S, D/2]
    cos, sin = ang.cos(), ang.sin()
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class ToyBlock(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        d, H, Hk = cfg.d_model, cfg.n_heads, cfg.n_kv_heads
        self.cfg = cfg
        self.hd = d // H
        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, H * self.hd, bias=False)
        self.wk = nn.Linear(d, Hk * self.hd, bias=False)
        self.wv = nn.Linear(d, Hk * self.hd, bias=False)
        self.wo = nn.Linear(H * self.hd, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.act_name = cfg.act
        act = act_swiglu if cfg.act == "swiglu" else act_relu
        if cfg.n_experts:
            E, Fe = cfg.n_experts, cfg.d_expert
            gated = cfg.act == "swiglu"
            self.router = nn.Linear(d, E, bias=False)
            self.gate_up = nn.Parameter(torch.randn(E, (2 if gated else 1) * Fe, d) / math.sqrt(d))
            self.down = nn.Parameter(torch.randn(E, d, Fe) / math.sqrt(Fe))
            self._moe_gated = gated
        else:
            Fd = cfg.d_ff
            self.w_gate = nn.Linear(d, Fd, bias=False) if cfg.act == "swiglu" else None
            self.w_up = nn.Linear(d, Fd, bias=False)
            self.w_down = nn.Linear(Fd, d, bias=False)
        self._act = act
        if cfg.conv:
            self.conv_w = nn.Parameter(torch.randn(d, cfg.conv_kernel) * 0.3)

    # ---------------------------------------------------------------- MLP views
    def mlp(self):
        if self.cfg.n_experts:
            return MoEMLP(self.gate_up, self.down, self._act, gated=self._moe_gated)
        return DenseMLP(None if self.w_gate is None else self.w_gate.weight, self.w_up.weight,
                        self.w_down.weight, self._act)

    def route(self, u):
        scores = torch.softmax(self.router(u).float(), dim=-1)
        w, idx = torch.topk(scores, self.cfg.top_k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        return idx, w, scores

    # ---------------------------------------------------------------- pieces
    def attention(self, x, pos, kv):
        """x: [b, S, d]. kv: None (full causal, no cache) or (cache, slot, rows)."""
        b, S, _ = x.shape
        H, Hk, hd = self.cfg.n_heads, self.cfg.n_kv_heads, self.hd
        h = self.norm1(x)
        q = self.wq(h).view(b, S, H, hd).transpose(1, 2)
        k = self.wk(h).view(b, S, Hk, hd).transpose(1, 2)
        v = self.wv(h).view(b, S, Hk, hd).transpose(1, 2)
        q, k = rope(q, pos, self.cfg.rope_theta), rope(k, pos, self.cfg.rope_theta)
        if kv is None:
            K, V = k, v
            valid = torch.ones(b, S, dtype=torch.bool, device=x.device)
            q_pos0 = 0
        else:
            cache, slot, rows = kv
            cache.write(slot, rows, pos, k, v)
            K, V, valid = cache.read(slot, rows, cache.end(pos, S))
            q_pos0 = pos
        T = K.shape[2]
        qi = (q_pos0 + torch.arange(S, device=x.device)).view(S, 1)
        ki = torch.arange(T, device=x.device).view(1, T)
        # padding queries still attend to themselves so outputs stay finite (they are never used)
        mask = ((ki <= qi).unsqueeze(0) & valid.unsqueeze(1)) | (ki == qi).unsqueeze(0)  # [b, S, T]
        rep = H // Hk
        K = K.repeat_interleave(rep, dim=1)
        V = V.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask.unsqueeze(1))
        o = o.transpose(1, 2).reshape(b, S, H * hd)
        return x + self.wo(o)

    def mlp_input(self, x, kv, pos=0):
        u = self.norm2(x)
        if self.cfg.conv:
            Kc = self.cfg.conv_kernel
            b, S, d = u.shape
            uin = u.float()
            if kv is None:
                state = torch.zeros(b, d, Kc - 1, dtype=torch.float32, device=u.device)
            else:
                cache, slot, rows = kv
                state = cache.conv_get("mlp", slot, rows)
                padm = None if isinstance(pos, torch.Tensor) else cache.pad_rows(rows, pos, pos + S)
                if padm is not None and bool(padm.any()):  # padding contributes nothing to the conv (= zero initial state)
                    uin = uin.masked_fill(padm.unsqueeze(-1), 0.0)
            seq = torch.cat([state, uin.transpose(1, 2)], dim=-1)  # [b, d, Kc-1+S]
            out = F.conv1d(seq, self.conv_w.float().unsqueeze(1), groups=d)  # [b, d, S]
            if kv is not None:
                cache.conv_set("mlp", slot, rows, seq[..., -(Kc - 1):].contiguous())
            u = (u.float() + out.transpose(1, 2)).to(u.dtype)
        return u

    def forward(self, x, pos=0, kv=None, k_capture: int = 0):
        x = self.attention(x, pos, kv)
        u = self.mlp_input(x, kv, pos)
        snap = None
        m = self.mlp()
        flat = u.reshape(-1, u.shape[-1])
        if self.cfg.n_experts:
            idx, w, scores = self.route(flat)
            a, y, yk = m.full(flat, idx, w, k_capture)
            if k_capture:
                snap = SnapAct(a, yk, idx, scores, w)
        else:
            a, y = m.full(flat)
            if k_capture:
                snap = SnapAct(a[:, :k_capture], F.linear(a[:, :k_capture], m.down[:, :k_capture]))
        return x + y.view_as(x), snap


class ToyLoopedTransformer(nn.Module):
    def __init__(self, cfg: ToyConfig, seed: int = 0):
        super().__init__()
        g = torch.random.fork_rng(devices=[])
        with g:
            torch.manual_seed(seed)
            self.cfg = cfg
            d = cfg.d_model
            self.embed = nn.Embedding(cfg.vocab, d)
            self.prelude = nn.ModuleList([ToyBlock(cfg) for _ in range(cfg.n_prelude)])
            self.core = nn.ModuleList([ToyBlock(cfg) for _ in range(cfg.n_core)])
            self.coda = nn.ModuleList([ToyBlock(cfg) for _ in range(cfg.n_coda)])
            self.norm_f = RMSNorm(d)
            self.head = nn.Linear(d, cfg.vocab, bias=False)
            if cfg.loop_style == "prelude_injected":
                self.inject = nn.Linear(2 * d, d, bias=False)
            elif cfg.loop_style == "restart_with_messages":
                self.msg_gate = nn.Linear(2 * d, d, bias=False)
                self.msg_proj = nn.Linear(d, d, bias=False)
            # make passes matter: scale core residual contributions a bit
            for blk in self.core:
                with torch.no_grad():
                    blk.wo.weight.mul_(0.5)

    def pass_input(self, e, h_prev, p):
        style = self.cfg.loop_style
        if style == "repeat_stack":
            return e if p == 0 else h_prev
        if style == "prelude_injected":
            s = torch.zeros_like(e) if p == 0 else h_prev
            return self.inject(torch.cat([s, e], dim=-1))
        if style == "restart_with_messages":
            if p == 0:
                return e
            return e + torch.tanh(self.msg_gate(torch.cat([e, h_prev], dim=-1))) * self.msg_proj(h_prev)
        raise ValueError(style)

    @torch.no_grad()
    def forward(self, ids, num_passes=None):
        """Reference full-sequence forward at fixed depth (no cache)."""
        P = num_passes or self.cfg.default_passes
        e = self.embed(ids)
        for blk in self.prelude:
            e, _ = blk(e)
        h = None
        for p in range(P):
            x = self.pass_input(e, h, p)
            for blk in self.core:
                x, _ = blk(x)
            h = x
        out = h
        for blk in self.coda:
            out, _ = blk(out)
        return self.head(self.norm_f(out))


class ToyAdapter(LoopedAdapter):
    name = "toy"
    supported_transformers = None

    @property
    def graph_safe(self):
        # the fp32 MoE path uses a host-synchronising expert loop; the grouped (bf16/fp16) path is safe
        return not (self.is_moe and self.dtype not in (torch.bfloat16, torch.float16))

    def __init__(self, model: ToyLoopedTransformer):
        super().__init__()
        self.model = model
        cfg = model.cfg
        self.cfg = cfg
        self.activation_kind = "signed" if cfg.act == "swiglu" else "nonneg"
        self.is_moe = cfg.n_experts > 0
        self.n_core = cfg.n_core
        self.hidden_size = cfg.d_model
        self.default_passes = cfg.default_passes
        width = cfg.d_expert if self.is_moe else cfg.d_ff
        for i in range(cfg.n_core):
            self.mlp_width[i] = width
            self.snap_k[i] = width  # until calibration/permutation sets a smaller slice
        self.max_passes = cfg.default_passes

    @property
    def device(self):
        return self.model.head.weight.device

    @property
    def dtype(self):
        return self.model.head.weight.dtype

    # ------------------------------------------------------------------ cache
    def new_cache(self, batch, max_len, max_passes):
        cfg = self.cfg
        self.max_passes = max_passes
        n = cfg.n_prelude + cfg.n_core * max_passes + cfg.n_coda
        conv = {"mlp": cfg.d_model} if cfg.conv else None
        return PassKVCache(n, batch, cfg.n_kv_heads, cfg.d_model // cfg.n_heads, max_len, self.dtype,
                           self.device, conv_dims=conv, conv_kernel=cfg.conv_kernel)

    def core_slot(self, p, i):
        return self.cfg.n_prelude + p * self.cfg.n_core + i

    def _coda_slot(self, j):
        return self.cfg.n_prelude + self.cfg.n_core * self.max_passes + j

    # ------------------------------------------------------------------ pieces
    def prelude(self, ids, pos, cache, rows):
        e = self.model.embed(ids)
        for j, blk in enumerate(self.model.prelude):
            e, _ = blk(e, pos, (cache, j, rows))
        return e

    def init_state(self, pre):
        return None

    def pass_input(self, pre, h_prev, p):
        return self.model.pass_input(pre, h_prev, p)

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        blk = self.model.core[i]
        k = self.snap_k[i] if capture else 0
        return blk(x, pos, (cache, self.core_slot(p, i), rows), k_capture=k)

    def core_layer_snapshot(self, i, x, p, pos, cache, rows):
        blk = self.model.core[i]
        kv = (cache, self.core_slot(p, i), rows)
        x = blk.attention(x, pos, kv)
        u = blk.mlp_input(x, kv, pos)
        flat = u.reshape(-1, u.shape[-1])
        k = self.snap_k[i]
        m = blk.mlp()
        if self.is_moe:
            idx, w, scores = blk.route(flat)
            a, y = m.prefix(flat, idx, w, k)
            snap = SnapAct(a, y.to(flat.dtype), idx, scores, w)
            resume = dict(x=x, flat=flat, idx=idx, w=w, y=y)
        else:
            a, y = m.prefix(flat, k)
            snap = SnapAct(a, y)
            resume = dict(x=x, flat=flat, y=y)
        return Snapshot(i, snap, resume)

    def core_layer_finish(self, snap: Snapshot):
        i, r = snap.layer, snap.resume
        blk = self.model.core[i]
        m = blk.mlp()
        k = self.snap_k[i]
        if self.is_moe:
            y = m.suffix(r["flat"], r["idx"], r["w"], k, r["y"])
        else:
            y = m.suffix(r["flat"], k, r["y"])
        return r["x"] + y.view_as(r["x"])

    def coda(self, h, pre, pos, cache, rows):
        out = h
        for j, blk in enumerate(self.model.coda):
            out, _ = blk(out, pos, (cache, self._coda_slot(j), rows))
        return self.model.head(self.model.norm_f(out))

    def reference_forward(self, ids, num_passes):
        return self.model(ids, num_passes)

    def stage0_features(self, pre, h_prev, h_prev2, p):
        return {}

    # ------------------------------------------------------------------ cost model
    def layer_cost(self, ctx_len):
        c = self.cfg
        d, H, Hk = c.d_model, c.n_heads, c.n_kv_heads
        hd = d // H
        attn = 2 * d * (H * hd + 2 * Hk * hd) + 2 * H * hd * d + 4 * H * hd * ctx_len
        if self.is_moe:
            mlp = 2 * d * c.n_experts + c.top_k * 2 * d * c.d_expert * (3 if c.act == "swiglu" else 2)
        else:
            mlp = 2 * d * c.d_ff * (3 if c.act == "swiglu" else 2)
        return {"attn": float(attn), "mlp": float(mlp)}

    def prelude_coda_cost(self, ctx_len):
        lc = self.layer_cost(ctx_len)
        return (self.cfg.n_prelude + self.cfg.n_coda) * (lc["attn"] + lc["mlp"]) + 2 * self.cfg.d_model * self.cfg.vocab

    def mlp_handles(self):
        return {i: blk for i, blk in enumerate(self.model.core)}

    def permute_layer(self, i, perm):
        from ..permutation import permute_dense_, permute_moe_
        blk = self.model.core[i]
        if self.is_moe:
            permute_moe_(blk.gate_up.data, blk.down.data, perm, gated=blk._moe_gated)
        else:
            permute_dense_(None if blk.w_gate is None else blk.w_gate.weight.data, blk.w_up.weight.data,
                           blk.w_down.weight.data, perm)


def make_toy(name="toy-tiny", seed=0, device="cuda", dtype=torch.float32, **kw):
    cfg = ToyConfig.preset(name, **kw)
    m = ToyLoopedTransformer(cfg, seed=seed).to(device=device, dtype=dtype).eval()
    return m
