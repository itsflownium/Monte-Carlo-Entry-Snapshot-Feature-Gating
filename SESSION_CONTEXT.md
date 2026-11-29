# Session 1 Context & Design History (MCFG v2)

This file captures the context, design discussions, hypotheses, and open questions carried over from the initial planning session for **MCFG v2** (Monte Carlo Entry-Snapshot Feature Gating for Looped Transformers). See `PLAN.md` for the full implementation blueprint.

## Overview
- **Goal:** Design and evaluate **MCFG v2**, a training-free adaptive-depth gate for looped transformers.
- **Primary target:** `thinkingmachines/TML-d24-varloop-research`, with planned transfer and comparison across `ByteDance/Ouro-1.4B-Thinking` / `Ouro-2.6B-Thinking` and `tomg-group-umd/huginn-0125`.
- **Scope:** General-purpose adaptive compute across both reasoning workloads (CoT, multi-hop logic, agentic coding) and ordinary non-reasoning text/code.

## Key Design Discussions & Decisions

1. **Reusable Entry-Snapshot Gate & 2-Stage Cascade**
   - Before running an additional recurrent pass, compute a small, reusable snapshot of the looped core's entry layer.
   - Use a novelty score to decide whether to:
     - **Halt** (`novelty < tau_low`) and discard only the cheap snapshot;
     - **Proceed** (`novelty > tau_high`) while reusing 100% of the snapshot computation; or
     - **Escalate to a mid-core check** (`tau_low <= novelty <= tau_high`) for uncertain tokens.

2. **Stop/Continue Baseline & Asymmetric Thresholds**
   - Always continue until `min_passes`; always stop at `max_passes`.
   - Calibrate `tau_low`, `tau_high`, and `tau_mid` asymmetrically on held-out mixed-domain prompts (text + code + CoT).
   - Favor avoiding false stops (prematurely halting) over false proceeds, assuming an extra pass is cheaper than corrupting an intermediate computation.
   - *Note:* The proposed percentile rules in `PLAN.md` are hypotheses to validate empirically, not established thresholds.

3. **Feature Sampling & GPU Memory Access**
   - Calibrate offline "sentinel" hidden units whose cross-pass changes correlate with downstream output changes, and combine them with randomly selected units (70% sentinel / 30% random safety net).
   - Permute MLP hidden-unit weights offline so the sampled slice `0:k` is contiguous in memory, reducing scattered GPU memory reads and allowing exact prefix/suffix matmul reuse.
   - *Note:* Both the predictive value of sentinel units and the real wall-clock GPU speedup still need benchmarking.

4. **Activation-Aware Handling (SwiGLU vs. Non-Negative Activations)**
   - Negative activations matter specifically for models using signed activations like SwiGLU/GeGLU (including the discussed TML/Inkling, Ouro, and Huginn models).
   - Handle activations automatically:
     - Signed activations (SwiGLU/GeGLU): signed 3-state firing (`-1 / 0 / +1`).
     - Non-negative activations (ReLU/ReLU²): ordinary 2-state firing (`0 / +1`).
   - Also evaluate a continuous signed-delta metric (`mc_delta`) as a threshold-free alternative.

5. **MoE Expert Switching**
   - When an MoE router activates a newly routed expert that was not active in the previous pass, its internal hidden activations have no directly comparable prior activation.
   - Proposed rule: treat prior internal activation as `0` for newly routed experts, and compare expert contributions after projection into the shared residual space where outputs are directly comparable.
   - *Note:* Untested hypothesis; needs validation.

6. **Per-Pass KV & Short-Convolution Caches**
   - TML/Inkling is described as maintaining separate per-loop-pass KV caches and short-convolution state.
   - If a token exits early at pass `k`, deeper passes `k+1..T_max` could be missing entries for that token, affecting subsequent tokens.
   - Proposed mitigations:
     1. Carry forward / copy the halted pass's slice into deeper passes (`slice_fill`).
     2. Chunk-synchronized halting (`chunk_sync`) or a `min_passes` floor.
     3. Optional lightweight KV-dropout adaptation (LoRA) if zero-shot carry-forward degrades quality.
   - *Note:* Cache carry-forward quality is a major empirical unknown and is the first checkpoint to test.

7. **Prefill vs. Decode & Model Comparison**
   - Prefill processes prompt tokens in parallel and populates caches; decode generates one token at a time.
   - Default to fixed-depth prefill (`gate_prefill=False`) and apply per-token gating during decode, keeping prefill gating as an explicit ablation.
   - Discussion compared Inkling 2 Mini and `TML-d24-varloop-research` as sharing the prelude / looped-core / coda layout during both phases, differing mainly in pass-count training (Mini fixed at 3 passes vs. varloop supporting variable pass counts).
   - *Verification needed:* Confirm these architecture, cache-layout, activation, and pass-count claims directly against authoritative model docs/code before implementing adapters.

8. **Evaluation Strategy**
   - Start with toy-model mathematical correctness tests and a TML cache carry-forward sanity check.
   - Compare exact novelty scores (`r = 1.0`) and sampled variants against fixed-depth, coda-confidence, state-delta, logit-KL, and model-native halting baselines.
   - Sweep sampling fractions and threshold presets across reasoning and non-reasoning datasets, tracking both theoretical FLOPs and real wall-clock latency (`ms/token`).

## Current State & Next Steps Before Implementation
- **Code status:** No code has been written yet.
- **Open empirical questions:**
  1. Does per-pass KV/conv cache carry-forward preserve output quality when decode tokens halt early?
  2. Does MCFG deliver real wall-clock latency and FLOP wins over simpler baselines across reasoning and non-reasoning tasks?
- **Pre-implementation check:** Verify the exact `TML-d24-varloop-research` (and Ouro / Huginn) model architecture, activation functions, per-pass cache structure, and pass-count behavior from the actual model code/checkpoints.
