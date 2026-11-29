"""Per-pass KV / conv-state cache with carry-forward for halted tokens.

Looped models keep a separate cache entry per (pass, layer). When a token halts after pass p,
its slots for passes p+1..max_passes are never computed. This cache supports two policies:

* ``fill``: copy the token's pass-p entry into every deeper pass slot (carry-forward). This also
  overwrites any half-written entry left by a snapshot of pass p+1 (snapshot-layer rollback).
* ``mask``: leave the deeper slots empty and mark them invalid so attention skips them.

Rows: all methods take an optional ``rows`` LongTensor selecting batch rows (active-token
compaction). ``None`` means all rows.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch


def _sel(t: torch.Tensor, rows: Optional[torch.Tensor]) -> torch.Tensor:
    return t if rows is None else t.index_select(0, rows)


class PassKVCache:
    def __init__(
        self,
        n_slots: int,
        batch: int,
        n_kv_heads: int,
        head_dim: int,
        max_len: int,
        dtype: torch.dtype,
        device: torch.device,
        conv_dims: Optional[Dict[str, int]] = None,
        conv_kernel: int = 4,
    ):
        self.n_slots = n_slots
        self.batch = batch
        self.max_len = max_len
        self.k = torch.zeros(n_slots, batch, n_kv_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.written = torch.zeros(n_slots, batch, max_len, dtype=torch.bool, device=device)
        # positions that are left-padding (never valid keys for any slot)
        self.pad = torch.zeros(batch, max_len, dtype=torch.bool, device=device)
        # True while every slot is written at every position up to the current one (no "mask" policy
        # holes): attention validity is then just ~pad, which adapters can memoise per step.
        self.uniform = True
        self.has_pad = False
        # conv states: name -> [n_slots, batch, dim, kernel-1] (fp32)
        self.conv_kernel = conv_kernel
        self.conv: Dict[str, torch.Tensor] = {}
        for name, dim in (conv_dims or {}).items():
            self.conv[name] = torch.zeros(n_slots, batch, dim, conv_kernel - 1, dtype=torch.float32, device=device)

    # ---------------------------------------------------------------- positions
    graph_T: Optional[int] = None  # static read length while capturing / replaying CUDA graphs

    def end(self, pos, S: int) -> int:
        """Length of the key range to read for queries at pos..pos+S-1."""
        if isinstance(pos, torch.Tensor):
            assert self.graph_T is not None, "tensor positions require graph_T"
            return self.graph_T
        return pos + S

    @staticmethod
    def positions(pos, S: int, device) -> torch.Tensor:
        return pos + torch.arange(S, device=device)

    # ---------------------------------------------------------------- KV
    def write(self, slot: int, rows: Optional[torch.Tensor], pos, k: torch.Tensor, v: torch.Tensor):
        """k, v: [b, H, S, D] written at positions pos..pos+S-1 (pos may be a 0-dim device tensor)."""
        S = k.shape[2]
        if isinstance(pos, torch.Tensor):
            assert rows is None
            ix = pos + torch.arange(S, device=k.device)
            self.k[slot].index_copy_(2, ix, k)
            self.v[slot].index_copy_(2, ix, v)
            self.written[slot].index_fill_(1, ix, True)
            return
        if rows is None:
            self.k[slot, :, :, pos:pos + S] = k
            self.v[slot, :, :, pos:pos + S] = v
            self.written[slot, :, pos:pos + S] = True
        else:
            self.k[slot, rows, :, pos:pos + S] = k
            self.v[slot, rows, :, pos:pos + S] = v
            self.written[slot, rows, pos:pos + S] = True

    def set_padding(self, attention_mask: torch.Tensor):
        """attention_mask: [B, T0] with 0 at left-padding positions."""
        T0 = attention_mask.shape[1]
        self.pad[:, :T0] = ~attention_mask.bool()
        self.has_pad = bool(self.pad.any())

    def pad_rows(self, rows: Optional[torch.Tensor], start: int, end: int) -> torch.Tensor:
        return _sel(self.pad, rows)[:, start:end]

    def read(self, slot: int, rows: Optional[torch.Tensor], end: int):
        """Returns K, V [b, H, end, D] and valid [b, end] (written and not padding)."""
        if rows is None:
            return (self.k[slot, :, :, :end], self.v[slot, :, :, :end],
                    self.written[slot, :, :end] & ~self.pad[:, :end])
        return (self.k[slot].index_select(0, rows)[:, :, :end],
                self.v[slot].index_select(0, rows)[:, :, :end],
                self.written[slot].index_select(0, rows)[:, :end] & ~self.pad.index_select(0, rows)[:, :end])

    def invalidate(self, slots: Sequence[int], rows: Optional[torch.Tensor], pos: int):
        for s in slots:
            if rows is None:
                self.written[s, :, pos] = False
            else:
                self.written[s, rows, pos] = False

    def carry_forward(self, src_slots: Sequence[int], dst_slots: Sequence[Sequence[int]],
                      rows: Optional[torch.Tensor], pos: int, policy: str = "fill"):
        """For each core layer i: copy entry at src_slots[i] (pass p) into every slot in dst_slots[i]
        (passes p+1..max) at position ``pos`` for ``rows``. With policy="mask" the deeper slots are
        marked invalid instead. Either way any half-written snapshot entry is replaced."""
        for src, dsts in zip(src_slots, dst_slots):
            if not dsts:
                continue
            idx = torch.as_tensor(list(dsts), device=self.k.device)
            if policy == "fill":
                if rows is None:
                    self.k[idx, :, :, pos] = self.k[src, :, :, pos].unsqueeze(0)
                    self.v[idx, :, :, pos] = self.v[src, :, :, pos].unsqueeze(0)
                    self.written[idx, :, pos] = self.written[src, :, pos].unsqueeze(0)
                else:
                    for d in dsts:
                        self.k[d, rows, :, pos] = self.k[src, rows, :, pos]
                        self.v[d, rows, :, pos] = self.v[src, rows, :, pos]
                        self.written[d, rows, pos] = self.written[src, rows, pos]
            elif policy == "mask":
                self.uniform = False
                for d in dsts:
                    if rows is None:
                        self.written[d, :, pos] = False
                    else:
                        self.written[d, rows, pos] = False
            else:
                raise ValueError(f"unknown kv policy {policy}")

    # ---------------------------------------------------------------- conv state
    def conv_get(self, name: str, slot: int, rows: Optional[torch.Tensor]) -> torch.Tensor:
        return _sel(self.conv[name][slot], rows)

    def conv_set(self, name: str, slot: int, rows: Optional[torch.Tensor], state: torch.Tensor):
        if rows is None:
            self.conv[name][slot] = state
        else:
            self.conv[name][slot, rows] = state

    def conv_snapshot(self, slots: Sequence[int]) -> Dict[str, torch.Tensor]:
        """Scratch copy of conv states for ``slots`` (all rows) taken before a tentative pass."""
        idx = torch.as_tensor(list(slots), device=self.pad.device)
        return {name: t.index_select(0, idx).clone() for name, t in self.conv.items()}

    def conv_carry_forward(self, pre_step: Dict[str, torch.Tensor], pre_slots: Sequence[int],
                           src_slots: Sequence[int], dst_slots: Sequence[Sequence[int]],
                           rows: Optional[torch.Tensor]):
        """Conv states are rolling buffers of the last (kernel-1) inputs. For a halted token, a deeper
        pass's buffer must advance by the token's *pass-p* input (the newest column of the pass-p
        buffer), starting from the deeper buffer's value *before* this decode step (``pre_step``,
        captured by :meth:`conv_snapshot` over ``pre_slots``)."""
        if not self.conv:
            return
        pos_of = {s: j for j, s in enumerate(pre_slots)}
        for name, t in self.conv.items():
            for src, dsts in zip(src_slots, dst_slots):
                newest = _sel(t[src], rows)[..., -1:]
                for d in dsts:
                    before = _sel(pre_step[name][pos_of[d]], rows)
                    upd = torch.cat([before[..., 1:], newest], dim=-1)
                    if rows is None:
                        t[d] = upd
                    else:
                        t[d, rows] = upd

    def conv_restore(self, pre_step: Dict[str, torch.Tensor], pre_slots: Sequence[int], slots: Sequence[int],
                     rows: Optional[torch.Tensor]):
        pos_of = {s: j for j, s in enumerate(pre_slots)}
        for name, t in self.conv.items():
            for s in slots:
                src = _sel(pre_step[name][pos_of[s]], rows)
                if rows is None:
                    t[s] = src
                else:
                    t[s, rows] = src


# ============================================================================== indexed (paged) storage
import contextlib
import contextvars

_STORAGE = contextvars.ContextVar("mcfg_kv_storage", default="dense")


@contextlib.contextmanager
def kv_storage(kind: str):
    """Within this context, PassKVCache(...) constructs the given storage ("dense" | "indexed")."""
    tok = _STORAGE.set(kind)
    try:
        yield
    finally:
        _STORAGE.reset(tok)


def _new_cache(cls, *args, **kwargs):
    if cls is PassKVCache and _STORAGE.get() == "indexed":
        return object.__new__(IndexedPassKVCache)
    return object.__new__(cls)


PassKVCache.__new__ = _new_cache  # type: ignore[assignment]


class IndexedPassKVCache(PassKVCache):
    """Per-pass KV with one physical copy per written entry (plan Fix H).

    ``ptr[slot, b, t]`` points into a row pool; carry-forward makes a halted token's deeper-pass
    slots *point at* its last completed pass instead of copying, so halted tokens add no KV memory.
    Reads gather rows through the pointer table (extra memory traffic -- this is a memory/speed trade).
    """

    def __init__(self, n_slots, batch, n_kv_heads, head_dim, max_len, dtype, device, conv_dims=None, conv_kernel=4):
        self.n_slots, self.batch, self.max_len = n_slots, batch, max_len
        self.H, self.D, self.dtype, self.device = n_kv_heads, head_dim, dtype, device
        self.cap = max(1024, batch * max_len * 4)
        self.kp = torch.zeros(self.cap, n_kv_heads, head_dim, dtype=dtype, device=device)
        self.vp = torch.zeros_like(self.kp)
        self.used = 0
        self.ptr = torch.full((n_slots, batch, max_len), -1, dtype=torch.long, device=device)
        self.pad = torch.zeros(batch, max_len, dtype=torch.bool, device=device)
        self.uniform = True
        self.has_pad = False
        self.graph_T = None
        self.conv_kernel = conv_kernel
        self.conv = {name: torch.zeros(n_slots, batch, dim, conv_kernel - 1, dtype=torch.float32, device=device)
                     for name, dim in (conv_dims or {}).items()}

    @property
    def written(self):
        return self.ptr >= 0

    def _grow(self, need):
        while self.used + need > self.cap:
            self.cap *= 2
            self.kp = torch.cat([self.kp, torch.zeros_like(self.kp)], 0)
            self.vp = torch.cat([self.vp, torch.zeros_like(self.vp)], 0)

    def write(self, slot, rows, pos, k, v):
        assert not isinstance(pos, torch.Tensor), "indexed storage does not support CUDA-graph positions"
        b, H, S, D = k.shape
        n = b * S
        self._grow(n)
        ix = torch.arange(self.used, self.used + n, device=self.device)
        self.used += n
        self.kp[ix] = k.permute(0, 2, 1, 3).reshape(n, H, D)
        self.vp[ix] = v.permute(0, 2, 1, 3).reshape(n, H, D)
        if rows is None:
            self.ptr[slot, :, pos:pos + S] = ix.view(b, S)
        else:
            self.ptr[slot, rows, pos:pos + S] = ix.view(b, S)

    def read(self, slot, rows, end):
        p = self.ptr[slot, :, :end] if rows is None else self.ptr[slot].index_select(0, rows)[:, :end]
        pad = self.pad[:, :end] if rows is None else self.pad.index_select(0, rows)[:, :end]
        valid = (p >= 0) & ~pad
        g = p.clamp_min(0)
        K = self.kp[g].permute(0, 2, 1, 3)
        V = self.vp[g].permute(0, 2, 1, 3)
        return K, V, valid

    def invalidate(self, slots, rows, pos):
        for s in slots:
            if rows is None:
                self.ptr[s, :, pos] = -1
            else:
                self.ptr[s, rows, pos] = -1

    def carry_forward(self, src_slots, dst_slots, rows, pos, policy="fill"):
        for src, dsts in zip(src_slots, dst_slots):
            for d in dsts:
                if policy == "fill":
                    if rows is None:
                        self.ptr[d, :, pos] = self.ptr[src, :, pos]
                    else:
                        self.ptr[d, rows, pos] = self.ptr[src, rows, pos]
                else:
                    self.uniform = False
                    if rows is None:
                        self.ptr[d, :, pos] = -1
                    else:
                        self.ptr[d, rows, pos] = -1

    def physical_rows(self) -> int:
        """Distinct physical KV rows currently referenced (memory actually needed)."""
        p = self.ptr[self.ptr >= 0]
        return int(torch.unique(p).numel())

    def dense_rows(self) -> int:
        """Rows a dense per-pass cache would hold for the same written entries."""
        return int((self.ptr >= 0).sum())
