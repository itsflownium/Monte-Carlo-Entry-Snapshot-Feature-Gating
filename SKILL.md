---
name: ash-setup
description: Set up ASH (per-token adaptive depth) for a looped / recurrent-depth language model (TML varloop, Ouro, Huginn, or a custom looped model) and serve it as an OpenAI-compatible API. Use when the user asks to speed up, wrap, gate, calibrate, or serve a looped transformer with ASH.
---

# ASH setup

Follow `AGENTS.md` (shipped with the package) step by step. In short:

1. `ash doctor --json`: GPU, CUDA, and whether the installed `transformers` supports the model family.
2. `ash inspect MODEL --json`: resolves the adapter and verifies the wrapper reproduces the model
   exactly. On `AUTODETECT_FAILED`, write a `LoopSpec` (see AGENTS.md §2b). On
   `EQUIVALENCE_MISMATCH`, fix it and retry. On `NOT_LOOPED`, stop: ASH does not apply.
3. Use the bundled calibration, or `ash calibrate MODEL --json` (ask the user first: GPU minutes).
4. `ash init MODEL --yes --json` then `ash serve --config ash.yaml`.

Ask the user before: `--allow-download` (large weights), calibrating, or `--host` other than 127.0.0.1.
Report the `usage.ash` block from a test request (average passes per token, compute ratio) and the
auto-mode choice, so the user sees what ASH actually does for their model.
