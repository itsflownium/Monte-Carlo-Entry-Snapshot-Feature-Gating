"""Held-out calibration data (strictly disjoint from every evaluation set).

Calibration pool = WikiText-103 *train* (prose) + GSM8K *train* (chain-of-thought math) + CodeParrot
*valid* (Python). Evaluation uses WikiText-103 test, GSM8K test, MATH-500, HumanEval/MBPP, TriviaQA
validation and synthetic N-hop -- none of which overlap with the pool.
"""
from __future__ import annotations

import itertools
from typing import List, Optional

import torch

SOURCES = {
    "text": ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", lambda r: r["text"]),
    "cot": ("openai/gsm8k", "main", "train", lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}"),
    "code": ("codeparrot/codeparrot-clean-valid", None, "train", lambda r: r["content"]),
}


def _stream(name, config, split):
    from datasets import load_dataset
    if config is None:
        return load_dataset(name, split=split, streaming=True)
    return load_dataset(name, config, split=split, streaming=True)


def text_pool(kind: str, n: int, min_chars: int = 400, skip: int = 0) -> List[str]:
    name, config, split, fmt = SOURCES[kind]
    out = []
    buf = ""
    for r in itertools.islice(_stream(name, config, split), skip, None):
        t = fmt(r)
        if kind == "text":  # wikitext rows are lines; join paragraphs
            buf += t
            if len(buf) < min_chars:
                continue
            t, buf = buf, ""
        if len(t) >= min_chars or kind == "cot":
            out.append(t)
        if len(out) >= n:
            break
    return out


def calibration_prompts(tokenizer, n: int = 48, max_len: int = 384, offset: int = 0,
                        device: str = "cuda", bos: Optional[int] = None) -> List[torch.Tensor]:
    """n prompts, equal thirds prose / CoT / code, each truncated to max_len tokens. ``offset`` selects
    a disjoint slice of the same pool (used for the auto-mode / smoke-check hold-out)."""
    per = (n + 2) // 3
    out = []
    for kind in ("text", "cot", "code"):
        for t in text_pool(kind, per, skip=offset * 50):
            ids = tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_len]
            if bos is not None:
                ids = torch.cat([torch.tensor([[bos]]), ids[:, : max_len - 1]], 1)
            if ids.shape[1] >= 16:
                out.append(ids.to(device))
    return out[:n] if len(out) >= n else out


EVAL_SOURCES = {
    "wikitext_test": ("Salesforce/wikitext", "wikitext-103-raw-v1", "test", lambda r: r["text"]),
    "gsm8k_test": ("openai/gsm8k", "main", "test", lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}"),
    "humaneval": ("openai/openai_humaneval", None, "test", lambda r: r["prompt"] + r["canonical_solution"]),
}


def eval_texts(tokenizer, per_source: int = 8, max_len: int = 256, device: str = "cuda"):
    """Benchmark texts (WikiText-103 test, GSM8K test with CoT answers, HumanEval prompt+solution) --
    disjoint from the calibration pool. Returns {source: [ids, ...]}."""
    out = {}
    for name, (ds, cfg, split, fmt) in EVAL_SOURCES.items():
        texts, buf = [], ""
        for r in _stream(ds, cfg, split):
            t = fmt(r)
            if name == "wikitext_test":
                buf += t
                if len(buf) < 800:
                    continue
                t, buf = buf, ""
            texts.append(t)
            if len(texts) >= per_source:
                break
        ids = [tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_len].to(device) for t in texts]
        out[name] = [i for i in ids if i.shape[1] >= 16]
    return out
