"""CUDA-graph acceleration of single-token decode (plan Fix F).

Decode with eager PyTorch is launch-bound (~20k tiny kernels per token on TML). ``GraphedAdapter``
wraps an adapter and, for single-token calls (S == 1, batch 1), captures each piece of a decode step --
prelude, every (pass, core layer) call, snapshot / finish pieces, coda -- as a CUDA graph the first
time it is seen, then replays it. Keys include the static key length (``graph_T`` bucket) since the
attention reads a fixed-size slice of the per-pass cache; the current position is a device tensor.

Correctness rules:
* Graphs bake in tensor addresses, so the proxy owns one persistent cache (reset between generate
  calls) and copies every tensor argument into a static input buffer before replay.
* Warm-up runs before capture execute the piece once; conv states (the only non-idempotent cache
  state) are saved before and restored after, so the replay that follows is the only real update.
* Prefill (S > 1), batched decode (B > 1) and anything else unusual fall through to the eager adapter.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

import torch

from .adapters.base import SnapAct, Snapshot

_METHODS = ("prelude", "core_layer", "core_layer_snapshot", "core_layer_finish", "coda")
DEFAULT_BUCKETS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def attention_bucket(length, fallback, buckets=DEFAULT_BUCKETS):
    return next((size for size in buckets if size >= length), fallback)


def _flatten(obj, out: List[torch.Tensor]):
    """Replace tensors by placeholders; return a structure template."""
    if isinstance(obj, torch.Tensor):
        out.append(obj)
        return ("T", len(out) - 1)
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, [_flatten(o, out) for o in obj])
    if isinstance(obj, dict):
        return ("dict", {k: _flatten(v, out) for k, v in obj.items()})
    if isinstance(obj, SnapAct):
        return ("SnapAct", {f.name: _flatten(getattr(obj, f.name), out) for f in dataclasses.fields(obj)})
    if isinstance(obj, Snapshot):
        return ("Snapshot", (obj.layer, _flatten(obj.snap, out), _flatten(obj.resume, out)))
    return ("V", obj)


def _unflatten(tpl, ts: List[torch.Tensor]):
    kind, val = tpl
    if kind == "T":
        return ts[val]
    if kind == "list":
        return [_unflatten(v, ts) for v in val]
    if kind == "tuple":
        return tuple(_unflatten(v, ts) for v in val)
    if kind == "dict":
        return {k: _unflatten(v, ts) for k, v in val.items()}
    if kind == "SnapAct":
        return SnapAct(**{k: _unflatten(v, ts) for k, v in val.items()})
    if kind == "Snapshot":
        layer, snap, resume = val
        return Snapshot(layer, _unflatten(snap, ts), _unflatten(resume, ts))
    return val


def _sig(tpl, ts):
    """Hashable signature of non-tensor structure + tensor shapes/dtypes."""
    kind, val = tpl
    if kind == "T":
        t = ts[val]
        return ("T", tuple(t.shape), str(t.dtype))
    if kind in ("list", "tuple"):
        return (kind, tuple(_sig(v, ts) for v in val))
    if kind in ("dict", "SnapAct"):
        return (kind, tuple((k, _sig(v, ts)) for k, v in sorted(val.items())))
    if kind == "Snapshot":
        return (kind, val[0], _sig(val[1], ts), _sig(val[2], ts))
    if hasattr(val, "graph_key"):
        return (kind, val.graph_key())
    if isinstance(val, (int, float, str, bool, type(None), torch.dtype)):
        return (kind, val)
    return (kind, id(val))


class _Graph:
    def __init__(self, g, in_bufs, out_tpl, out_ts):
        self.g, self.in_bufs, self.out_tpl, self.out_ts = g, in_bufs, out_tpl, out_ts


class GraphedAdapter:
    """Drop-in proxy around a LoopedAdapter that replays decode pieces as CUDA graphs."""

    def __init__(self, adapter, buckets=DEFAULT_BUCKETS):
        self.__dict__["ad"] = adapter
        self.__dict__["buckets"] = buckets
        self.__dict__["graphs"] = {}
        self.__dict__["pool"] = torch.cuda.graph_pool_handle()
        self.__dict__["cache"] = None
        self.__dict__["pos_buf"] = torch.zeros((), dtype=torch.long, device="cuda")
        self.__dict__["stream"] = torch.cuda.Stream()
        self.__dict__["n_captured"] = 0
        self.__dict__["n_replayed"] = 0
        adapter.enable_graph_mode()

    def __getattr__(self, name):
        return getattr(self.ad, name)

    def __setattr__(self, name, value):
        setattr(self.ad, name, value)

    # ------------------------------------------------------------------ cache ownership
    def new_cache(self, batch, max_len, max_passes):
        c = self.cache
        if (c is not None and c.batch == batch and c.max_len >= max_len and getattr(c, "_P", None) == max_passes):
            c.k.zero_(); c.v.zero_(); c.written.zero_(); c.pad.zero_()
            for t in c.conv.values():
                t.zero_()
            c.uniform = True
            c.has_pad = False
            c.graph_T = None
            c.__dict__.pop("_ctx_memo", None)
            self.ad.max_passes = max_passes
            return c
        self.graphs.clear()
        T = max(max_len, 512)
        T = next((b for b in self.buckets if b >= T), T)
        c = self.ad.new_cache(batch, T, max_passes)
        c._P = max_passes
        self.__dict__["cache"] = c
        return c

    # ------------------------------------------------------------------ dispatch
    def _graphable(self, x, cache, rows) -> bool:
        return (rows is None and cache is self.cache and torch.is_tensor(x) and x.dim() >= 2
                and x.shape[0] == 1 and x.shape[1] == 1 and cache.uniform and not cache.has_pad)

    def _bucket(self, pos: int) -> int:
        return min(attention_bucket(pos + 1, self.cache.max_len, self.buckets), self.cache.max_len)

    def _call(self, name, fn, args: tuple, pos: int, cache):
        T = self._bucket(pos)
        ts: List[torch.Tensor] = []
        tpl = _flatten(args, ts)
        key = (name, T, _sig(tpl, ts))
        gr = self.graphs.get(key)
        self.pos_buf.fill_(pos)
        cache.graph_T = T
        try:
            if gr is None:
                gr = self._capture(fn, tpl, ts, cache)
                self.graphs[key] = gr
                self.__dict__["n_captured"] += 1
            for b, t in zip(gr.in_bufs, ts):
                if b.data_ptr() != t.data_ptr():
                    b.copy_(t)
            gr.g.replay()
            self.__dict__["n_replayed"] += 1
            return _unflatten(gr.out_tpl, gr.out_ts)
        finally:
            cache.graph_T = None

    def _capture(self, fn, tpl, ts, cache):
        in_bufs = [t.clone() for t in ts]
        args = _unflatten(tpl, in_bufs)
        saved_conv = {n: t.clone() for n, t in cache.conv.items()}
        s = self.stream
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn(*args, self.pos_buf)
                for n, t in cache.conv.items():
                    t.copy_(saved_conv[n])
        torch.cuda.current_stream().wait_stream(s)
        # private memory pool per graph: with a shared pool, replaying an earlier-captured graph could
        # overwrite outputs of a later one that the gate still needs (replay order depends on decisions)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = fn(*args, self.pos_buf)
        for n, t in cache.conv.items():
            t.copy_(saved_conv[n])
        out_ts: List[torch.Tensor] = []
        out_tpl = _flatten(out, out_ts)
        return _Graph(g, in_bufs, out_tpl, out_ts)

    # ------------------------------------------------------------------ wrapped protocol
    def prelude(self, ids, pos, cache, rows):
        if self._graphable(ids, cache, rows) and isinstance(pos, int):
            return self._call("prelude", lambda i, pt: self.ad.prelude(i, pt, cache, None), (ids,), pos, cache)
        return self.ad.prelude(ids, pos, cache, rows)

    def core_layer(self, i, x, p, pos, cache, rows, capture=False):
        if self._graphable(x, cache, rows) and isinstance(pos, int):
            return self._call(("core", i, p, capture),
                              lambda xx, pt: self.ad.core_layer(i, xx, p, pt, cache, None, capture=capture),
                              (x,), pos, cache)
        return self.ad.core_layer(i, x, p, pos, cache, rows, capture=capture)

    def core_range(self, i0, i1, x, p, pos, cache, rows, capture=()):
        capture = tuple(sorted(capture))
        if self._graphable(x, cache, rows) and isinstance(pos, int):
            return self._call(("range", i0, i1, p, capture),
                              lambda xx, pt: self.ad.core_range(i0, i1, xx, p, pt, cache, None, capture),
                              (x,), pos, cache)
        return self.ad.core_range(i0, i1, x, p, pos, cache, rows, capture)

    def run(self, key, fn, args: tuple, pos: int):
        """Graph an arbitrary pure-tensor function of ``args`` (e.g. the gate's scoring)."""
        ts: List[torch.Tensor] = []
        _flatten(args, ts)
        if self.cache is None or not self.cache.uniform or any(t.shape[0] != 1 for t in ts if t.dim() > 0):
            return fn(*args)
        return self._call(("fn", key), lambda *a: fn(*a[:-1]), args, pos, self.cache)

    def core_layer_snapshot(self, i, x, p, pos, cache, rows):
        if self._graphable(x, cache, rows) and isinstance(pos, int):
            out = self._call(("snap", i, p), lambda xx, pt: self.ad.core_layer_snapshot(i, xx, p, pt, cache, None),
                             (x,), pos, cache)
            self.__dict__["_last_pos"] = pos
            sn = Snapshot(out.layer, out.snap, dict(out.resume))
            sn.pass_idx = p  # finish graphs must be distinct per pass (their outputs stay alive)
            return sn
        return self.ad.core_layer_snapshot(i, x, p, pos, cache, rows)

    def core_layer_finish(self, snap: Snapshot):
        pos = self.__dict__.get("_last_pos")
        cache = self.cache
        lead = next((v for v in snap.resume.values() if torch.is_tensor(v)), None)
        if (pos is not None and lead is not None and cache is not None and cache.uniform
                and snap.snap.act.shape[0] == 1):
            layer = snap.layer

            def fin(sn, pt):
                return self.ad.core_layer_finish(sn)
            return self._call(("finish", layer, getattr(snap, "pass_idx", None)), fin, (snap,), pos, cache)
        return self.ad.core_layer_finish(snap)

    def coda(self, h, pre, pos, cache, rows):
        if self._graphable(h, cache, rows) and isinstance(pos, int):
            # logits leave the step (callers may keep them), so hand out a copy of the static buffer
            return self._call("coda", lambda hh, pp, pt: self.ad.coda(hh, pp, pt, cache, None), (h, pre), pos, cache).clone()
        return self.ad.coda(h, pre, pos, cache, rows)
