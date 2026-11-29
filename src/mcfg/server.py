"""OpenAI-compatible HTTP server around MCFGGenerator.

Endpoints: GET /v1/models, POST /v1/completions, POST /v1/chat/completions (both support
``stream: true`` via server-sent events), GET /health, GET /mcfg/status.

MCFG-specific request fields (optional): ``mcfg_mode`` (off | mcfg | hybrid | stage0 | auto),
``mcfg_preset`` (conservative | balanced | fast), ``min_passes``, ``max_passes``.
Responses carry ``usage.mcfg`` = {avg_passes, flops_ratio_vs_max_depth, halt_stage_counts, mode}.

Concurrency: requests are queued and served one generation at a time on the GPU (batch 1 uses the
CUDA-graph decode path, the fastest for latency). Requests that arrive together within
``batch_window_ms`` with the same settings are run as one left-padded batch.
"""
from __future__ import annotations

import asyncio
import copy
import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from .config import GateConfig
from .wrapper import MCFGGenerator


@dataclass
class _Job:
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    cfg: GateConfig
    stop: List[str]
    stream_q: Optional[queue.Queue] = None
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Optional[str] = None


class MCFGServerState:
    def __init__(self, gen: MCFGGenerator, tokenizer, model_name: str, automode: Optional[dict] = None,
                 batch_window_ms: float = 5.0, max_batch: int = 8):
        self.gen, self.tok, self.model_name = gen, tokenizer, model_name
        self.automode = automode
        self.base_cfg = copy.deepcopy(gen.config)
        self.q: "queue.Queue[_Job]" = queue.Queue()
        self.batch_window = batch_window_ms / 1000
        self.max_batch = max_batch
        self.stats = {"requests": 0, "tokens": 0, "passes_sum": 0.0}
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ config per request
    def config_for(self, body: dict, batch: int = 1) -> GateConfig:
        cfg = copy.deepcopy(self.base_cfg)
        mode = body.get("mcfg_mode")
        if body.get("mcfg_preset"):
            cfg.preset = body["mcfg_preset"]
        if mode == "auto" or (mode is None and self.automode):
            if self.automode:
                from .automode import apply_choice
                cfg = apply_choice(cfg, self.automode, batch)
        elif mode:
            cfg.mode = mode
        for k in ("min_passes", "max_passes"):
            if body.get(k) is not None:
                setattr(cfg, k, int(body[k]))
        from .config import Thresholds
        cfg.thresholds = Thresholds()  # pull calibrated thresholds for mode:preset
        return cfg

    # ------------------------------------------------------------------ worker
    def _loop(self):
        while True:
            job = self.q.get()
            batch = [job]
            if job.stream_q is None:
                deadline = time.time() + self.batch_window
                while len(batch) < self.max_batch and time.time() < deadline:
                    try:
                        j = self.q.get(timeout=max(0.0, deadline - time.time()))
                    except queue.Empty:
                        break
                    if j.stream_q is None and j.cfg == job.cfg and j.temperature == job.temperature:
                        batch.append(j)
                    else:
                        self._run([j])
            self._run(batch)

    def _run(self, jobs: List[_Job]):
        try:
            dev = torch.device(getattr(self.gen.adapter, "device", "cuda"))
            L = max(len(j.prompt_ids) for j in jobs)
            pad_id = getattr(self.tok, "pad_token_id", None) or 0
            ids = torch.full((len(jobs), L), pad_id, dtype=torch.long)
            mask = torch.zeros(len(jobs), L, dtype=torch.long)
            for r, j in enumerate(jobs):
                ids[r, L - len(j.prompt_ids):] = torch.tensor(j.prompt_ids)
                mask[r, L - len(j.prompt_ids):] = 1
            ids, mask = ids.to(dev), mask.to(dev)
            gen = MCFGGenerator(self.gen.adapter, jobs[0].cfg, self.gen.calib)
            gen._graphed = getattr(self.gen, "_graphed", None)
            cb = None
            if jobs[0].stream_q is not None:
                sq = jobs[0].stream_q
                cb = lambda t: sq.put(("token", int(t[0])))
            out = gen.generate(ids, max_new_tokens=max(j.max_tokens for j in jobs),
                               attention_mask=mask if len(jobs) > 1 else None,
                               eos_token_id=getattr(self.tok, "eos_token_id", None),
                               temperature=jobs[0].temperature, top_p=jobs[0].top_p, stream_callback=cb)
            self.gen._graphed = getattr(gen, "_graphed", None)
            summ = out.telemetry.summary()
            for r, j in enumerate(jobs):
                new = out.sequences[r, L:L + j.max_tokens].tolist()
                eos = getattr(self.tok, "eos_token_id", None)
                if eos is not None and eos in new:
                    new = new[: new.index(eos)]
                text = self.tok.decode(new, skip_special_tokens=True)
                finish = "length"
                for s in j.stop:
                    if s and s in text:
                        text, finish = text[: text.index(s)], "stop"
                if eos is not None and eos in out.sequences[r, L:].tolist():
                    finish = "stop"
                j.result = {"text": text, "completion_tokens": len(new), "prompt_tokens": len(j.prompt_ids),
                            "finish_reason": finish, "mcfg": {"mode": j.cfg.mode, **{k: summ.get(k) for k in (
                                "avg_passes", "flops_ratio_vs_max_depth", "halt_stage_counts", "decode_ms_per_step")}}}
                self.stats["requests"] += 1
                self.stats["tokens"] += len(new)
                self.stats["passes_sum"] += (summ.get("avg_passes") or 0) * len(new)
                if j.stream_q is not None:
                    j.stream_q.put(("done", j.result))
                j.done.set()
        except Exception as e:  # never kill the worker
            for j in jobs:
                j.error = f"{type(e).__name__}: {e}"
                if j.stream_q is not None:
                    j.stream_q.put(("error", j.error))
                j.done.set()


def _json_safe(o):
    import math
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


def build_app(state: MCFGServerState):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="MCFG (OpenAI-compatible)")

    def _prompt_ids(body, chat: bool) -> List[int]:
        if chat:
            msgs = body.get("messages") or []
            if hasattr(state.tok, "apply_chat_template") and getattr(state.tok, "chat_template", None):
                return state.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
            text = "".join(f"{m['role']}: {m['content']}\n" for m in msgs) + "assistant:"
        else:
            text = body.get("prompt", "")
            if isinstance(text, list):
                text = text[0] if text else ""
        return state.tok(text, add_special_tokens=True).input_ids

    def _job(body, chat, stream):
        if "messages" not in body and chat:
            raise HTTPException(400, "messages required")
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        return _Job(_prompt_ids(body, chat), int(body.get("max_tokens") or 128), float(body.get("temperature") or 0.0),
                    float(body.get("top_p") or 1.0), state.config_for(body), stop,
                    stream_q=queue.Queue() if stream else None)

    def _usage(r):
        return {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                "total_tokens": r["prompt_tokens"] + r["completion_tokens"], "mcfg": r["mcfg"]}

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": state.model_name, "object": "model", "owned_by": "mcfg"}]}

    @app.get("/mcfg/status")
    def status():
        s = dict(state.stats)
        s["avg_passes"] = s["passes_sum"] / max(1, s["tokens"])
        s["config"] = _json_safe(state.base_cfg.to_dict())
        s["automode"] = state.automode.get("choice") if state.automode else None
        return s

    async def _wait(job):
        await asyncio.get_running_loop().run_in_executor(None, job.done.wait)
        if job.error:
            raise HTTPException(500, job.error)
        return job.result

    def _stream(job, chat, rid, created):
        async def gen():
            loop = asyncio.get_running_loop()
            emitted = []
            prev_text = ""
            while True:
                kind, val = await loop.run_in_executor(None, job.stream_q.get)
                if kind == "token":
                    emitted.append(val)
                    text = state.tok.decode(emitted, skip_special_tokens=True)
                    delta, prev_text = text[len(prev_text):], text
                    if not delta:
                        continue
                    if chat:
                        chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": state.model_name,
                                 "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                    else:
                        chunk = {"id": rid, "object": "text_completion", "created": created, "model": state.model_name,
                                 "choices": [{"index": 0, "text": delta, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    fin = {"id": rid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created,
                           "model": state.model_name, "usage": _usage(val),
                           "choices": [{"index": 0, ("delta" if chat else "text"): ({} if chat else ""),
                                        "finish_reason": val["finish_reason"]}]}
                    yield f"data: {json.dumps(fin)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                else:
                    yield f"data: {json.dumps({'error': val})}\n\n"
                    return
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(body: dict):
        job = _job(body, False, bool(body.get("stream")))
        state.q.put(job)
        rid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if job.stream_q is not None:
            return _stream(job, False, rid, created)
        r = await _wait(job)
        return {"id": rid, "object": "text_completion", "created": created, "model": state.model_name,
                "choices": [{"index": 0, "text": r["text"], "finish_reason": r["finish_reason"], "logprobs": None}],
                "usage": _usage(r)}

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        job = _job(body, True, bool(body.get("stream")))
        state.q.put(job)
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if job.stream_q is not None:
            return _stream(job, True, rid, created)
        r = await _wait(job)
        return {"id": rid, "object": "chat.completion", "created": created, "model": state.model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": r["text"]},
                             "finish_reason": r["finish_reason"]}], "usage": _usage(r)}

    return app


def serve(gen: MCFGGenerator, tokenizer, model_name: str, host: str = "127.0.0.1", port: int = 8000,
          automode: Optional[dict] = None):
    import uvicorn
    state = MCFGServerState(gen, tokenizer, model_name, automode)
    uvicorn.run(build_app(state), host=host, port=port, log_level="info")
