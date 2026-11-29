# ASH: per-token adaptive depth for looped transformers

ASH wraps a **looped / recurrent-depth** language model (one whose core block runs several times per
token) and decides, for every generated token, whether another pass through the core is worth it.
It is training-free: a one-time calibration on held-out text sets the thresholds.

Before each extra pass the gate runs a cascade:

1. **Stage 0** (near-free): how much the state changed on the last pass, or the model's own signals
   (Ouro's exit gate, TML's message lookahead).
2. **Entry snapshot**: attention plus a small, importance-ordered slice of the first core layer's MLP.
   It measures how many features newly fire (signed, 3-state for SwiGLU). If the token keeps going,
   the snapshot work is reused.
3. **Mid-core check**, only for uncertain tokens.

A halted token's per-pass KV/conv cache slots are filled from its last completed pass.

Supported out of the box (verified against each model's own forward pass):

| model | family | transformers |
| --- | --- | --- |
| `thinkingmachines/TML-d24-varloop-research` | `inkling2_loop` (MoE, messages, per-pass KV + conv) | >= 5.24 |
| `thinkingmachines/Inkling-2-Mini` (official NVFP4 weights; no GPTQ/GGUF export) | `inkling2_loop` (fixed 3 passes; gate decides 1..3) | >= 5.24 |
| `ByteDance/Ouro-1.4B-Thinking`, `Ouro-2.6B-Thinking` | `ouro` (whole stack looped) | < 4.56 |
| `tomg-group-umd/huginn-0125` | `huginn_raven` (prelude-injected recurrence) | < 4.56 |

Any other looped model works through a `LoopSpec` (see `AGENTS.md`). Ordinary transformers are refused
(`NOT_LOOPED`).

## Install

```bash
pip install "ash[hf,serve]"        # plus a CUDA build of PyTorch
```

The model families need different `transformers` versions. Use one environment per family.

## Use it

**With a coding agent (recommended).** Point your agent at `AGENTS.md`, or install `SKILL.md` as a skill,
and ask it to "set up ASH for MODEL".

**Manually:**

```bash
ash doctor
ash init tomg-group-umd/huginn-0125 --allow-download     # checks, downloads, verifies, writes ash.yaml
ash serve --config ash.yaml                             # OpenAI-compatible API on 127.0.0.1:8000
```

**In Python:**

```python
import ash
from ash.loading import load_model

model, tok = load_model("ByteDance/Ouro-1.4B-Thinking")
gen = ash.wrap(model, calibration="Ouro-1.4B-Thinking.json")   # verifies equivalence first
out = gen.generate(tok("Hello", return_tensors="pt").input_ids.cuda(), max_new_tokens=64)
print(out.telemetry.summary())        # avg passes / token, compute vs full depth, halt stages
```

## What you get

* **Exactness checks.** `wrap()` refuses to gate unless the wrapper at fixed depth reproduces the model's
  own forward (fp32: ~1e-6 relative; bf16: within the model's own noise floor).
* **"Never worse" auto mode.** Calibration measures quality and speed of every mode and picks the fastest
  one within the quality tolerance, else `off` (plain full depth).
* **Fast decode.** Batch-1 decode is replayed as CUDA graphs with a Triton MoE kernel. At fixed depth this
  is 2.7-7.4× faster than each model's own `generate()` on an RTX PRO 6000.
* **Serving.** `ash serve` runs an OpenAI-compatible API with streaming. Every response carries
  `usage.ash` (average passes per token, compute ratio).
* **Quantized formats.** `ash export --format gptq|gguf` permutes first, then quantizes. GPTQ runs
  natively through `QuantLinear`. GGUF is a storage format here, dequantized on load (llama.cpp cannot
  run these architectures).

## Development

Tests run on a CUDA machine: `pytest tests/` for the toy model and units, and `pytest -m real` per
model environment. `scripts/remote.sh run '<cmd>'` syncs to the GPU box and runs there.
See `PLAN.md` for the full design.
