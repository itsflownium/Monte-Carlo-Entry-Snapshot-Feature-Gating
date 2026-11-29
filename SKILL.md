---
name: mcfg-setup
description: Set up MCFG (per-token adaptive depth) for a looped / recurrent-depth language model (TML varloop, Ouro, Huginn, or a custom looped model) and serve it as an OpenAI-compatible API. Use when the user asks to speed up, wrap, gate, calibrate, or serve a looped transformer with MCFG.
---

# MCFG setup

Follow `AGENTS.md` (shipped with the package) step by step. In short:

1. `mcfg doctor --json`: GPU, CUDA, and whether the installed `transformers` supports the model family.
2. `mcfg inspect MODEL --json`: resolves the adapter and verifies the wrapper reproduces the model
   exactly. On `AUTODETECT_FAILED`, write a `LoopSpec` (see AGENTS.md §2b). On
   `EQUIVALENCE_MISMATCH`, fix it and retry. On `NOT_LOOPED`, stop: MCFG does not apply.
3. Use the bundled calibration, or `mcfg calibrate MODEL --json` (ask the user first: GPU minutes).
4. `mcfg init MODEL --yes --json` then `mcfg serve --config mcfg.yaml`.

Ask the user before: `--allow-download` (large weights), calibrating, or `--host` other than 127.0.0.1.
Report the `usage.mcfg` block from a test request (average passes per token, compute ratio) and the
auto-mode choice, so the user sees what MCFG actually does for their model.
