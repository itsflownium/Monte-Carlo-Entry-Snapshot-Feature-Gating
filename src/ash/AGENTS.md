# Setting up ASH (instructions for coding agents)

ASH wraps a **looped / recurrent-depth** language model you run yourself and decides, per generated
token, whether another pass through the looped core is worth it. Follow these steps in order. Every
command supports `--json` (one JSON object on stdout) and `--yes` (never prompts). Read the `ok` field
and, on failure, the `error` code and `hint`.

## 0. Ask before costly or outward-facing actions

These need the user's explicit OK before you pass the flag:
* `--allow-download`: downloads model weights (TML varloop / Inkling 2 Mini ~20 GB, Huginn ~14 GB, Ouro 3-6 GB).
* `ash calibrate` / `ash init --calibrate`: minutes of GPU time.
* `ash serve --host 0.0.0.0` (or any non-local address): exposes the server on the network.

## 1. Check the environment

```bash
ash doctor --json
```

Needs a CUDA GPU. Model families need different `transformers` versions (the output says which
families the installed version supports):

| model_type | models | transformers |
| --- | --- | --- |
| `inkling2_loop` | thinkingmachines/TML-d24-varloop-research, thinkingmachines/Inkling-2-Mini (official NVFP4 weights) | >= 5.24 (built in) |
| `ouro` | ByteDance/Ouro-1.4B-Thinking, Ouro-2.6B-Thinking | < 4.56 (remote code) |
| `huginn_raven` | tomg-group-umd/huginn-0125 | < 4.56 (remote code) |

If the families you need disagree, use separate virtual environments (error `TRANSFORMERS_VERSION`).

## 2. Inspect the model

```bash
ash inspect MODEL --json            # add --allow-download if not cached (ask first)
```

This resolves the adapter and runs the **equivalence check**: the wrapper at fixed depth must
reproduce the model's own forward pass. Outcomes:

* `ok: true`: continue.
* `NOT_LOOPED`: an ordinary transformer (Llama, Qwen, ...). ASH cannot help it; stop and tell the user.
* `AUTODETECT_FAILED`: a looped model that is not built in. Write a `LoopSpec` (step 2b).
* `EQUIVALENCE_MISMATCH`: your `LoopSpec` / `step_fn` is wrong. Fix it using the reported
  logit difference and per-pass information, then re-run.

### 2b. Unknown looped model: write a LoopSpec

Read the model's modeling code, then describe it in Python (see `src/ash/spec.py` for all fields):

```python
import ash
from ash.spec import LoopSpec

spec = LoopSpec(
    name="my-looped-lm",
    loop_style="prelude_injected",      # repeat_stack | prelude_injected | restart_with_messages | custom
    hidden_size=..., n_kv_heads=..., head_dim=..., n_prelude_slots=..., n_coda_slots=...,
    embed_prelude=..., core_layers=[...], coda_head=...,   # callables using kv=(cache, slot, rows)
    inject=model.adapter,                # for prelude_injected
    step_fn=None,                        # required for loop_style="custom": (pre, h_prev, p) -> x
    reference_forward=lambda ids, P: model(ids, num_steps=P).logits,
)
gen = ash.wrap(model, spec=spec)        # runs the equivalence check; raises EQUIVALENCE_MISMATCH if wrong
```

`tests/test_spec_generic.py::toy_spec` is a complete worked example.

## 3. Calibrate (or use a bundled calibration)

Bundled calibrations exist for the supported checkpoints (`ash inspect` shows
`bundled_calibration`). Otherwise (ask first; takes GPU minutes):

```bash
ash calibrate MODEL --json --out MODEL.json
```

Calibration permutes MLP units (exact; outputs unchanged), picks thresholds by simulating the gate
on held-out text, and runs **auto mode**: it measures quality and speed of every mode and picks the
fastest one that keeps perplexity within the preset tolerance. If nothing beats plain full depth,
it picks `off`. ASH never makes the model slower or worse without saying so.

## 4. Write the config and serve

```bash
ash init MODEL --yes --json                          # writes ash.yaml (add --calibrate if needed)
ash serve --config ash.yaml                         # http://127.0.0.1:8000/v1, OpenAI-compatible
```

Any OpenAI client works. Extra request fields: `ash_mode` (`off|ash|hybrid|stage0|auto`),
`ash_preset` (`conservative|balanced|fast`), `min_passes`, `max_passes`. Every response includes
`usage.ash` with the average passes per token and the compute ratio vs full depth.

## Error codes

| code | meaning | what to do |
| --- | --- | --- |
| `NOT_LOOPED` | model has no loop | stop; ASH does not apply |
| `AUTODETECT_FAILED` | unknown looped model | write a LoopSpec (2b) |
| `EQUIVALENCE_MISMATCH` | wrapper output != model output | fix LoopSpec / step_fn |
| `TRANSFORMERS_VERSION` | wrong transformers for this family | use a separate env with the stated range |
| `NO_GPU` | no CUDA GPU | needs a CUDA machine |
| `CALIBRATION_MISSING` | no calibration | `ash calibrate` or `ash init --calibrate` (ask first) |
| `GUARDRAIL` | needs an explicit flag | ask the user, then pass the flag |

## MCP

`ash mcp` runs an MCP server over stdio with tools `doctor`, `inspect`, `calibrate`, `serve`,
`status`, `telemetry` (same guardrails).
