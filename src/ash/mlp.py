"""Split (prefix / suffix) MLP math shared by all adapters.

The snapshot runs only hidden units ``0:k`` of an MLP (after importance permutation those are the
sentinel + random units, contiguous in memory). On *proceed* the remaining units ``k:`` are
computed and added, which reproduces the full MLP exactly (in fp32; up to accumulation order in
bf16).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F

ActFn = Callable[[Optional[torch.Tensor], torch.Tensor], torch.Tensor]


def act_swiglu(g, u):
    return F.silu(g) * u


def act_relu(g, u):
    return F.relu(u)


def act_relu2(g, u):
    return F.relu(u).square()


def act_geglu(g, u):
    return F.gelu(g) * u


def make_softcapped_swiglu(gate_cap: float, up_cap: float) -> ActFn:
    """TML/Inkling-2 expert activation: softcap(g) * sigmoid(g) * softcap(u)."""

    def f(g, u):
        gf, uf = g.float(), u.float()
        out = torch.tanh(gf / gate_cap) * gate_cap * torch.sigmoid(gf) * (torch.tanh(uf / up_cap) * up_cap)
        return out.to(u.dtype)

    return f


SIGNED_ACTS = {"swiglu", "geglu", "softcapped_swiglu", "silu", "gelu"}
NONNEG_ACTS = {"relu", "relu2"}


@dataclass
class DenseMLP:
    """Views onto (already permuted) dense MLP weights. gate may be None for ungated MLPs."""

    gate: Optional[torch.Tensor]  # [F, d]
    up: torch.Tensor              # [F, d]
    down: torch.Tensor            # [d, F]
    act: ActFn
    up_bias: Optional[torch.Tensor] = None
    gate_bias: Optional[torch.Tensor] = None
    down_bias: Optional[torch.Tensor] = None

    @property
    def width(self) -> int:
        return self.up.shape[0]

    def _pre(self, x, lo, hi):
        g = None
        if self.gate is not None:
            g = F.linear(x, self.gate[lo:hi], None if self.gate_bias is None else self.gate_bias[lo:hi])
        u = F.linear(x, self.up[lo:hi], None if self.up_bias is None else self.up_bias[lo:hi])
        return g, u

    def acts(self, x, lo=0, hi=None):
        hi = self.width if hi is None else hi
        g, u = self._pre(x, lo, hi)
        return self.act(g, u)

    def prefix(self, x, k):
        a = self.acts(x, 0, k)
        y = F.linear(a, self.down[:, :k])
        return a, y

    def suffix(self, x, k, y_prefix):
        if k >= self.width:
            y = y_prefix
        else:
            a = self.acts(x, k, self.width)
            y = y_prefix + F.linear(a, self.down[:, k:])
        if self.down_bias is not None:
            y = y + self.down_bias
        return y

    def full(self, x):
        a = self.acts(x)
        y = F.linear(a, self.down, self.down_bias)
        return a, y


@dataclass
class MoEMLP:
    """Stacked-expert MoE. gate_up: [E, 2*Fe, d] (first half gate, second half up), or up only
    [E, Fe, d] when ungated; down: [E, d, Fe]. Routing is done by the caller (idx, weights)."""

    gate_up: torch.Tensor
    down: torch.Tensor
    act: ActFn
    gated: bool = True

    @property
    def width(self) -> int:
        return self.down.shape[2]

    def _expert_acts(self, e, xs, lo, hi):
        Fe = self.width
        if self.gated:
            g = F.linear(xs, self.gate_up[e, lo:hi])
            u = F.linear(xs, self.gate_up[e, Fe + lo:Fe + hi])
        else:
            g = None
            u = F.linear(xs, self.gate_up[e, lo:hi])
        return self.act(g, u)

    GEMV_MAX_PAIRS = 512  # decode-sized batches use the expert-indexed Triton GEMV (CUDA-graph safe)

    @staticmethod
    def grouped_ok(x) -> bool:
        return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and hasattr(torch, "_grouped_mm")

    def gemv_ok(self, x, idx) -> bool:
        return x.is_cuda and idx.numel() <= self.GEMV_MAX_PAIRS

    def _run_gemv(self, x, idx, w, lo, hi, want_acts):
        """Per (token, slot) pair: a = act(W_gu[e] x)[lo:hi]; y += w * W_d[e][:, lo:hi] a. No host sync."""
        from .kernels.moe_gemv import expert_gemv
        N, K = idx.shape
        d = x.shape[-1]
        Fe = self.width
        M = N * K
        tok = torch.arange(N, device=x.device).repeat_interleave(K)
        e = idx.reshape(-1)
        xs = x.index_select(0, tok)
        h = hi - lo
        if self.gated:
            if lo == 0 and hi == Fe:
                gu = expert_gemv(xs, self.gate_up, e, 0, 2 * Fe)
                g, u = gu[:, :Fe], gu[:, Fe:]
            else:
                g = expert_gemv(xs, self.gate_up, e, lo, h)
                u = expert_gemv(xs, self.gate_up, e, Fe + lo, h)
        else:
            g, u = None, expert_gemv(xs, self.gate_up, e, lo, h)
        a = self.act(g, u)
        yo = expert_gemv(a, self.down, e, 0, d, col_lo=lo, n_cols=h)
        yo = yo.float() * w.reshape(-1, 1).float()
        y = yo.view(N, K, d).sum(1)
        acts = a.view(N, K, h) if want_acts else None
        return acts, y, a

    def _pairs(self, x, idx):
        """Sort (token, slot) pairs by expert; all on device, no host sync (CUDA-graph safe)."""
        N, K = idx.shape
        E = self.down.shape[0]
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok, slot = order // K, order % K
        counts = torch.zeros(E, dtype=torch.int32, device=x.device).scatter_add_(
            0, flat, torch.ones_like(flat, dtype=torch.int32))
        offs = torch.cumsum(counts, 0, dtype=torch.int32)
        return tok, slot, offs

    def _run_grouped(self, x, idx, w, lo, hi, want_acts, pairs=None):
        N, K = idx.shape
        d = x.shape[-1]
        Fe = self.width
        tok, slot, offs = pairs if pairs is not None else self._pairs(x, idx)
        xs = x.index_select(0, tok)
        if self.gated:
            if lo == 0 and hi == Fe:
                gu = torch._grouped_mm(xs, self.gate_up.transpose(1, 2), offs=offs)
                g, u = gu[:, :Fe], gu[:, Fe:]
            else:
                g = torch._grouped_mm(xs, self.gate_up[:, lo:hi].transpose(1, 2), offs=offs)
                u = torch._grouped_mm(xs, self.gate_up[:, Fe + lo:Fe + hi].transpose(1, 2), offs=offs)
        else:
            g, u = None, torch._grouped_mm(xs, self.gate_up[:, lo:hi].transpose(1, 2), offs=offs)
        a = self.act(g, u)
        yo = torch._grouped_mm(a, self.down[:, :, lo:hi].transpose(1, 2), offs=offs)
        yo = yo.float() * w[tok, slot].unsqueeze(-1).float()
        y = torch.zeros(N, d, dtype=torch.float32, device=x.device).index_add_(0, tok, yo)
        acts = None
        if want_acts:
            acts = torch.zeros(N, K, hi - lo, dtype=x.dtype, device=x.device)
            acts[tok, slot] = a
        return acts, y, (tok, slot, offs), a

    def _run(self, x, idx, w, lo, hi, want_acts):
        if self.gemv_ok(x, idx):
            acts, y, _ = self._run_gemv(x, idx, w, lo, hi, want_acts)
            return acts, y
        if self.grouped_ok(x):
            acts, y, _, _ = self._run_grouped(x, idx, w, lo, hi, want_acts)
            return acts, y
        N, K = idx.shape
        d = x.shape[-1]
        y = torch.zeros(N, d, dtype=torch.float32, device=x.device)
        acts = torch.zeros(N, K, hi - lo, dtype=x.dtype, device=x.device) if want_acts else None
        if hi <= lo:
            return acts, y
        flat = idx.reshape(-1)
        for e in torch.unique(flat).tolist():
            pos = (flat == e).nonzero(as_tuple=True)[0]
            n, j = pos // K, pos % K
            a = self._expert_acts(e, x.index_select(0, n), lo, hi)
            if want_acts:
                acts[n, j] = a
            ye = F.linear(a, self.down[e, :, lo:hi]).float() * w[n, j].unsqueeze(-1).float()
            y.index_add_(0, n, ye)
        return acts, y

    def prefix(self, x, idx, w, k):
        a, y = self._run(x, idx, w, 0, k, True)
        return a, y

    def suffix(self, x, idx, w, k, y_prefix):
        _, y = self._run(x, idx, w, k, self.width, False)
        return (y_prefix.float() + y).to(x.dtype)

    def full(self, x, idx, w, k_capture: int = 0):
        """One pass over the routed experts (whole width). With k_capture > 0 also returns the snapshot
        units' activations [N, K, k] and their residual-space output (as the snapshot would see them)."""
        N, K = idx.shape
        d = x.shape[-1]
        Fe = self.width
        if self.gemv_ok(x, idx):
            _, y, a = self._run_gemv(x, idx, w, 0, Fe, False)
            if not k_capture:
                return None, y.to(x.dtype), None
            from .kernels.moe_gemv import expert_gemv
            acts = a[:, :k_capture].reshape(N, K, k_capture)
            yo = expert_gemv(a[:, :k_capture].contiguous(), self.down, idx.reshape(-1), 0, d, col_lo=0, n_cols=k_capture)
            yk = (yo.float() * w.reshape(-1, 1).float()).view(N, K, d).sum(1)
            return acts, y.to(x.dtype), yk.to(x.dtype)
        if self.grouped_ok(x):
            _, y, pairs, a = self._run_grouped(x, idx, w, 0, Fe, False)
            if not k_capture:
                return None, y.to(x.dtype), None
            tok, slot, offs = pairs
            acts = torch.zeros(N, K, k_capture, dtype=x.dtype, device=x.device)
            acts[tok, slot] = a[:, :k_capture]
            yo = torch._grouped_mm(a[:, :k_capture].contiguous(), self.down[:, :, :k_capture].transpose(1, 2), offs=offs)
            yk = torch.zeros(N, d, dtype=torch.float32, device=x.device).index_add_(
                0, tok, yo.float() * w[tok, slot].unsqueeze(-1).float())
            return acts, y.to(x.dtype), yk.to(x.dtype)
        y = torch.zeros(N, d, dtype=torch.float32, device=x.device)
        acts = torch.zeros(N, K, k_capture, dtype=x.dtype, device=x.device) if k_capture else None
        yk = torch.zeros(N, d, dtype=torch.float32, device=x.device) if k_capture else None
        flat = idx.reshape(-1)
        for e in torch.unique(flat).tolist():
            pos = (flat == e).nonzero(as_tuple=True)[0]
            n, j = pos // K, pos % K
            xs = x.index_select(0, n)
            gu = F.linear(xs, self.gate_up[e]) if self.gated else None
            if self.gated:
                a = self.act(gu[:, :Fe], gu[:, Fe:])
            else:
                a = self.act(None, F.linear(xs, self.gate_up[e]))
            we = w[n, j].unsqueeze(-1).float()
            y.index_add_(0, n, F.linear(a, self.down[e]).float() * we)
            if k_capture:
                acts[n, j] = a[:, :k_capture]
                yk.index_add_(0, n, F.linear(a[:, :k_capture], self.down[e, :, :k_capture]).float() * we)
        return acts, y.to(x.dtype), (yk.to(x.dtype) if k_capture else None)
