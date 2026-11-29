# Monte Carlo Entry-Snapshot Feature Gating (MCFG v2) for Looped Transformers

Build MCFG v2 in this repository — a training-free, activation-aware defensive importance-sampled entry-snapshot gate and evaluation suite across TML-d24-varloop-research, Ouro-Thinking, and Huginn-0125.

## 1. The Full Idea: Defensive Importance-Sampled Entry-Snapshot Gating (MCFG v2)

### Core Concept
Before paying for an extra recurrent pass `p + 1` through a looped transformer's shared core (up to a per-token budget cap `T_max`), execute a cheap, **reusable entry snapshot** of pass `p + 1` on a **defensive importance-sampled contiguous subset of units `S`**, fused with zero-cost deep-layer telemetry from pass `p`, to estimate whether pass `p + 1` activates meaningful new features:

- **If novelty < `tau_low`**: halt immediately, discard only the cheap entry snapshot (~5–8% of a pass), and send pass `p`'s state to the coda / output head.
- **If novelty > `tau_high`**: **reuse 100% of the snapshot computation** (zero wasted FLOPs), finish the remaining units/layers of pass `p + 1`, and repeat up to `T_max`.
- **If `tau_low <= novelty <= tau_high` (uncertain zone, 2-stage cascade)**: proceed to a mid-core checkpoint (e.g., Layer 12 in `TML-d24-varloop-research` or Layer 2 of 4 in `Huginn`), re-evaluate a second reusable snapshot, and halt if `< tau_mid` else finish cleanly.

A near-free **stage-0 pre-check** (Fix G) runs before the entry snapshot and can halt clearly easy tokens without paying for any attention; the full cascade is `stage 0 → entry snapshot → mid-core`.

This turns depth into a **training-free, per-token compute budget** across **both reasoning (long CoT, multi-hop logic, agentic coding) and non-reasoning workloads** (general prose, factual recall, standard code generation) — without paying the ~50%-per-pass cost of running the coda/unembedding head after every pass.

### Exact Gating Signal, Activation-Aware Firing & Threshold Choices

1. **Activation-Aware Feature Tracking (Signed SwiGLU/GeGLU vs. Non-Negative ReLU):**
   - The adapter inspects the model's MLP activation automatically:
     - **Signed activations (SwiGLU / GeGLU — used by `TML-d24-varloop-research`, `Ouro`, `Huginn`):** Preserve sign! Use **signed 3-state firing (`-1 / 0 / +1`)** with a medium per-layer RMS baseline (`alpha = 0.5 * rms_l`):
       - `a_i > +0.5 * rms_l` -> `+1` (positive feature active)
       - `a_i < -0.5 * rms_l` -> `-1` (negative/inhibitory steering feature active)
       - `|a_i| <= 0.5 * rms_l` -> `0` (background noise)
       - Both `0 -> -1` and `+1 -> -1` count as genuine directional novelty.
     - **Non-negative activations (ReLU / ReLU²):** Automatically use standard **2-state firing (`0 / +1`)**.
   - **Continuous signed shift (`mc_delta`):** `||a_S^(p+1) - a_S^(p)||_2 / (||a_S^(p)||_2 + eps)` — naturally captures positive activations, negative steering shifts, magnitude refinement, and sign flips across all activation types with no discrete cutoff.
   - **MoE expert-switching rule (`TML-d24-varloop-research`):** For experts reused across passes, compare sampled slice `0:k` against that same expert's previous activation; for **newly routed experts** (not active in pass `p`), treat `prev_act = 0` in neuron space so all active units register as newly firing, and compare shared residual-space output vectors (`y_snap^(p+1)` vs. `y_snap^(p)`) for `mc_delta`.

2. **Asymmetric Oracle-Calibrated Thresholds (`tau_low`, `tau_high`, `tau_mid`):**
   Because a **false halt** (stopping too early and corrupting a reasoning step) is much costlier than a **false proceed** (one extra pass on a single token, where `varloop`/`Huginn` remain stable), thresholds are calibrated asymmetrically on ~300 **strictly held-out** mixed unlabeled prompts (text + code + CoT, zero overlap with eval benchmarks):
   - **`tau_low` (STOP cutoff) — Strict:** 5th–10th percentile of *"still thinking"* passes (`KL(p_p || p_final) >= 0.05` or top-1 changes). Only halts immediately when genuinely quiet (`>= 90–95%` recall on useful loops).
   - **`tau_high` (LET-THROUGH cutoff) — Medium:** 60th–70th percentile of *"done"* passes. Lets promising features flow straight through at zero wasted compute instead of trapping them in Stage 2.
   - **`tau_mid` (Stage-2 mid-core cutoff) — Balanced:** Cost-sensitive cutoff targeting `>= 95%` recall on *"still thinking"* passes.
   - **Three standard operating presets swept in evaluation:** `conservative` (98% recall target), `balanced` (95% recall target, default), and `fast` (90% recall target).

### How All Major Issues Are Fixed

#### Fix A — Monte Carlo Catch-22 & GPU Speed: Defensive Importance-Sampled Permutation
Uniform random sampling misses narrow ~20-neuron circuits ~35–55% of the time and causes slow random GPU gathers.
1. **Domain-general offline calibration (zero gradients, ~300 held-out mixed prompts — general text + code + CoT):** Run passes `1..T_max` once and score every MLP unit `i` by its **pass-sensitivity leverage** (how strongly unit `i`'s cross-pass activation shift correlates with downstream logit KL shift `KL(p_t || p_{t+1})`). Top-scoring neurons act as early-warning **sentinel** neurons.
2. **Exact permutation-invariant packing (70% sentinel + 30% random safety net):** Reorder MLP hidden units offline once so the front contiguous slice `0:k` contains **70% top-leverage sentinel units** (high recall on sparse circuits) **+ 30% randomly shuffled units** (defensive safety net against blind spots on unfamiliar prompts). Because MLP hidden units are permutation-invariant, the model's full-pass math is **100% unchanged**, both `W_up[:k]` and `W_up[k:]` are fast coalesced dense matmuls, and **100% of the snapshot is reused on `proceed`**. Keep `k` a multiple of 32 (and support block-aligned permutation for future native NVFP4/MXFP8 block-quantized kernels; HF `transformers` dequantizes `varloop` to BF16 at load time where arbitrary neuron permutation is exact).
3. **MoE router-guided prioritization (`TML-d24-varloop-research`):** The router (`d_model -> 128`) costs <0.01% of a pass and immediately tells us which 8 of 128 experts want to fire; prioritize probing **newly routed experts** (`prev_act = 0`) and highest-router-weight experts first, reusing them on `proceed`.
   - **Per-expert calibration data budget:** sentinel ranking is per expert, and with top-8 of 128 routing each expert sees only ~1/16 of calibration tokens. Calibration therefore runs until **every expert has at least `N_min` routed tokens** (default 2,000; extra calibration prompts are drawn from the same held-out pool), and reports per-expert token counts. Experts still below `N_min` use a **shrunk mix** — sentinel share scales down toward 0% (pure random snapshot) as their token count falls — so noisy rankings never dominate.
4. **Circuit-reuse-safe estimators on the exact same snapshot:** Compare `mc_union` (vs. passes `1..p`), `mc_prev` (vs. pass `p` only), and continuous signed `mc_delta`.

#### Fix B — Entry-Layer Blindness, Prefill Safety & Later-Loop Features
In deep looped cores (`L = 12` in `varloop`, `L = 24` in `Ouro`, `L = 4` in `Huginn`), features may emerge in deeper layers, later loops, or prompt tokens:
1. **Free deep-layer telemetry from pass `p`:** Pass `p` already ran all deep layers `0..L-1`, so tracking whether deep layers shifted on pass `p` vs. `p-1` costs **0 extra FLOPs**.
2. **All-layer message-gate lookahead (`TML-d24-varloop-research`, verified in code):** each pass restarts from the pre-loop states and receives *messages* from the previous pass (`Inkling2LoopMessageAttentionResidual` over the previous pass's block states + output). Every core layer `l in 6..17` mixes 4 messages (q, k, v, mlp) into its Q/K/V and MLP inputs through rank-64 `Inkling2LoopMessageGate`s (`(1 - forget) * h + gate * message`, tanh gates). Because messages depend only on pass `p`'s outputs, the message vectors and gate values for **all 12 layers** of pass `p+1` can be computed *before* running Layer 6 — a small fraction of a pass — and their change vs. pass `p` is a stage-0 / lookahead signal.
3. **2-stage cascaded snapshot (general across all looped models):** Clear halt (`< tau_low`) and clear proceed (`> tau_high`) decide at the entry layer (~8% cost); uncertain tokens check a second reusable snapshot at mid-core (`L // 2`).
   - **Honest cost accounting:** reaching mid-core means running the full layers `0..L//2-1` of pass `p+1` (~50% of a pass), so an escalate-then-halt token wastes ~50%, not ~8%. FLOPs telemetry records the actual cost per decision path (`halt@entry`, `proceed@entry`, `halt@mid`, `proceed@mid`).
   - **Cost-aware calibration of the uncertain band:** `tau_low` / `tau_high` are chosen jointly to minimize expected cost `= P(escalate) * P(halt@mid | escalate) * 0.5 + snapshot cost` subject to the preset's false-halt recall target. If escalation doesn't pay for itself on the calibration set, the band collapses (`tau_low = tau_high`) and the model runs 1-stage — reported in the calibration output.
4. **Prefill vs. decode gating mode (`gate_prefill=False` default):** Because intermediate reasoning results in `varloop` often form on prompt tokens first (and prefill is already parallel GEMM-bound), default to fixed-depth prefill and per-token MCFG during **decode**, with `gate_prefill=True` available as an explicit ablation.
5. **Minimum-depth / patience guard (`min_passes` / patience):** Prevents premature halting on multi-step computations where pass 1 sets up intermediate routing before new features fire on pass 2. (Extended for deep unrolls in Fix I.)

#### Fix C — Per-Pass KV & Conv-State Holes (`TML-d24-varloop-research`)
**Verified: all three target models keep a separate cache per (pass, layer).**
- **TML varloop:** one cache layer per layer visit — slot `24 + (p-1)*12 + i` for pass `p >= 1` (0-based) and core position `i` (48 slots at 3 passes). Each layer also keeps **4 short-conv states** (keys, values, post-attention, post-MLP; kernel 4; full-attention layers use a *dynamic* short conv with per-token weights), all per pass.
- **Ouro:** `UniversalTransformerCache` slot `current_ut * num_hidden_layers + layer_idx` (96 slots for 1.4B at 4 steps, 192 for 2.6B). No conv state.
- **Huginn:** `HuginnDynamicCache` with a slot per core-block call per step. Huginn already ships **cache lookup strategies** for this exact problem: `latest-m4` (use the latest available entry for the same core layer — a native carry-forward) and `compress-s16` (reuse 16 slots). The Huginn adapter uses these natively instead of our copy logic where they match.

Halting token `t` at pass `k` leaves blank token-`t` slots in passes `k+1..T_max`:
1. **Tier 1 (near-zero-cost per-token):** **KV & conv-state carry-forward** — in HuggingFace `DynamicCache`, write token `t`'s pass-`k` 1-token K/V slice (`[B, 8, 1, head_dim]`) and conv-state into passes `k+1..T_max` (a few KB slice copy, microseconds; in paged serving engines, zero-copy pointer aliasing). Note 10 of 12 `varloop` layers use a 1,024-token sliding window so carried-forward entries naturally age out.
   - **Snapshot-layer rollback (required):** the entry snapshot (and a Stage-2 mid-core check) already runs layers of pass `k+1` and writes token `t`'s K/V and conv-state for those layers. On halt, those half-computed entries are **overwritten** with the carried-forward pass-`k` values, exactly like the empty slots — never left as-is. Conv-state is a rolling buffer, so the snapshot's update is applied to a scratch copy and only committed on proceed (rollback = drop the scratch copy).
   - **Halting is transactional:** each tentative pass writes to a staging area; `commit()` on proceed, `rollback_and_carry()` on halt. This keeps the cache consistent for every layer regardless of where the decision happened.
2. **Tier 2 (zero-retrain fallback):** **Chunk-synchronized halting** (halt across short token chunks/clauses) or a `min_passes` KV floor.
3. **Tier 3 (optional lightweight adaptation):** Tiny ~100-step **KV-dropout LoRA** (randomly carrying forward pass-`k` KVs during fine-tuning) if zero-shot carry-forward shows any residual drop.

#### Fix D — Per-Token Overhead (GPU Sync, Python Dispatch) Must Not Eat the Savings
Driving layers one at a time from Python and reading a decision back every pass can cost more than a skipped pass on small models (Ouro-1.4B, Huginn), making Checkpoint 3 fail for engineering reasons rather than scientific ones.
1. **Decisions stay on the GPU:** novelty, threshold comparison, and the halt mask are computed as GPU tensors; the halted-token KV carry-forward and active-token compaction are applied with masked/indexed GPU ops. The host reads back **at most one small flag per pass** ("any token still active?"), never per-token scores; telemetry is accumulated on-GPU and copied once at the end of generation.
2. **CUDA graphs / `torch.compile`:** capture graphs for the fixed-shape pieces — full pass, entry snapshot, suffix finish, mid-core snapshot, coda — per batch-size bucket, so a pass is a single graph launch, not dozens of kernel launches.
3. **Static cache buffers:** preallocate per-pass KV/conv buffers to `max_passes` and `max_len` (static cache), so carry-forward is an in-place indexed copy with no reallocation and graphs stay valid.
4. **Overhead budget gate:** before any MCFG latency number is reported, measure **wrapper with gating off vs. the model's own `generate()`** at the same fixed depth. The wrapper's fixed-depth overhead must be `<= 5%` ms/token at batch 1; if it isn't, fix the engineering first.
5. **Batch-1 fallback switch:** if a model's per-pass cost is so small that even the optimized gate can't pay for itself, `wrap()` reports it (from the overhead benchmark) and recommends `chunk_sync` gating (decide once per chunk of tokens) instead of per-token.

#### Fix E — Real Weight Layouts & Numerical Tolerance for Permutation
1. **Layout coverage:** the permuter handles separate `gate_proj` / `up_proj`, fused `gate_up_proj` (permute both halves with the same index), stacked MoE expert tensors `[E, d_ff, d_model]` (per-expert permutation), and always permutes the matching **`down_proj` columns** so the output is unchanged. Tied/shared weights across passes are permuted once (the core is weight-tied, so one permutation applies to every pass).
2. **Dtype-aware exactness:** permutation alone is exact in any dtype. The **split prefix + suffix matmul** is exact in fp32 (`atol = 1e-5`), but in bf16/fp16 the different accumulation order gives small differences. Tests use `atol = 1e-5` in fp32 and a documented bf16 tolerance (relative error `<= 1e-2` on MLP outputs, plus a check that greedy-decoded tokens match on a fixed prompt set); the on-wrap equivalence check uses the same dtype-aware tolerance.
3. **Quantized checkpoints:** TML varloop ships NVFP4 experts + MXFP8 (last four layers) + BF16 elsewhere, and the transformers docs state it **dequantizes these on load** — so on the HF path the weights are plain bf16 and any neuron permutation is exact. If weights are kept quantized (a future native NVFP4/MXFP8 path, or int8/FP8 loads), only block-aligned permutation is allowed (block size read from the quant config — not yet verified for TML); otherwise `wrap()` dequantizes or falls back to the no-reuse snapshot and logs it.
4. **Real layouts in the targets (verified):** TML experts are **stacked 3D tensors** — fused `gate_up_proj` `(128, 2*1152, 2304)` (first half gate, second half up) and `down_proj` `(128, 2304, 1152)`; Huginn uses one fused `fc` `Linear(5280, 2*17920)` (first half gate) + `proj`; Ouro uses separate `gate_proj` / `up_proj` / `down_proj`. All three are covered by the permuter. Note TML's per-expert width is only 1,152 units, so `k` per expert is small (e.g. 96–128 at ~10%) and is chosen per expert, 32-aligned.

#### Fix L — "Never Worse" Automatic Mode Selection
MCFG must never make a model slower or worse without saying so.
1. **Measured at calibration, per model and per batch-size bucket:** quality (perplexity / greedy-token agreement vs. full depth on the held-out pool, with KV carry-forward active) and speed (ms/token) for each mode: `off` (plain full depth), `chunk_sync`, per-token `mcfg`, `hybrid`, and stage-0-only.
2. **Auto-select:** the fastest mode that meets the preset's quality target becomes the default for that model and batch size; if no gated mode beats `off` on speed while meeting quality, the default is `off` — MCFG then does nothing rather than hurting the model.
3. **Safe pass range per model:** each model's calibration file records the pass range gating may use. TML varloop was post-trained at 3 passes and its card warns it may behave unpredictably at other counts (e.g. SWE-bench Verified 56.3% at 1 pass vs. 78.7% at 3 and 79.6% at 5), so its default is **`min_passes = 3`, `max_passes = 5`** (gating decides whether to spend passes 4–5); gating below 3 passes is an explicit opt-in, and only enabled if calibration shows it meets the quality target.
4. **Carry-forward safety:** if quality with carry-forward fails the target on a model, the auto-selector switches that model to `chunk_sync` or a full-depth KV floor automatically.
5. **Reported, never silent:** `mcfg inspect` / `mcfg doctor` and the server's usage extension show the chosen mode, the measured speed and quality numbers, and why.

#### Fix M — Per-Model Environments (incompatible `transformers` requirements)
Verified: Ouro's card requires `transformers < 4.56.0` (recommends 4.54.1) with remote code, while TML varloop's `inkling2_loop` model ships inside recent `transformers` 5.x (exact first release not found; code references 5.40.0 as a future deprecation target). One environment cannot hold both.
1. `mcfg` itself declares a loose `transformers` range; **each adapter declares the range it supports**, and `wrap()` / `mcfg doctor` check it with a clear message.
2. Tests and benchmarks run in a **per-model `uv` environment matrix** (`env-tml`, `env-ouro`, `env-huginn`, plus `env-core` for the toy).
3. Option to remove the split later: vendor a patched copy of Ouro's `modeling_ouro.py` that runs on current `transformers`, accepted only if it passes the equivalence check against the original in the old environment.

#### Fix N — Attention Speed in the Reference Implementations
Verified: TML's `transformers` implementation is **eager attention only** (`_supports_sdpa = False`, `_supports_flash_attn = False`), and Huginn's own adaptive-compute generate says it "is NOT the most efficient implementation". Measuring speedups against slow references would overstate (or hide) MCFG's real value.
1. Adapters may provide an **SDPA / FlashAttention path** (with sliding-window and dynamic short-conv handling for TML), accepted only after the equivalence check against the eager reference.
2. Latency is reported against **two references**: the model's own HF `generate()` and, where available, a fixed-depth optimized runtime (the TML card lists vLLM / SGLang support), so results are honest against both.

#### Fix F — Fully On-GPU Decode Loop & Fused Gate Kernel (removes the fixed per-decision overhead)
Fix D still leaves one host read-back per pass plus several kernel launches per decision, which dominates on small models.
1. **Device-side loop control:** use CUDA graph **conditional / while nodes** (CUDA 12.4+) so the whole `snapshot → score → halt-or-finish → next pass` loop for a token step runs inside one graph with **zero host read-backs**; the host only launches one graph per decode step. Fallback when conditional nodes are unavailable: the Fix D one-flag-per-pass loop.
2. **Fused Triton gate kernel (`kernels/gate_fused.py`):** one kernel computes the snapshot prefix matmul (`gate`/`up` rows `0:k`), SwiGLU, 3-state firing or `mc_delta` against the previous pass, the threshold comparison, and writes the halt mask — replacing ~5–8 separate launches. A plain-PyTorch reference implementation is kept for testing and for non-CUDA debugging.
3. **Target:** per-decision overhead ≈ the snapshot's own compute, so Ouro-1.4B and Huginn become realistic speedup targets, not just TML varloop.

#### Fix G — Stage-0 Pre-Check (halt clearly easy tokens before paying for any attention)
The entry snapshot must run the entry layer's attention over the full KV cache, which is expensive on long contexts and wasted when the token halts.
1. **Stage 0 runs before the snapshot** using only near-free signals: pass-`p` deep-layer telemetry (already computed), TML's message-gate lookahead (`< 0.1%` of a pass), MoE router shift (`< 0.01%`), and `||h_p - h_{p-1}||`.
2. **Decision:** if stage 0 is confidently "done" (below a strict `tau_0`, calibrated to the same false-halt recall target as the preset), halt with **no attention and no snapshot cost**; otherwise go to the entry snapshot (stage 1), then mid-core (stage 2) as before. The cascade becomes `stage 0 → entry snapshot → mid-core`.
3. `tau_0` is calibrated with the same cost-aware procedure as the other thresholds; if stage 0 never halts anything safely on a model, it is disabled for that model and reported.

#### Fix H — Paged / Indexed KV Cache (carry-forward without memory growth)
Copy-based carry-forward saves compute but still stores a copy of each halted token's entry in every deeper pass's cache.
1. **Indexed cache:** keep **one physical copy** per (token, layer) and give each pass a block/index table pointing at it. A halted token's deeper-pass slots simply point at its pass-`k` entry; nothing is copied.
2. **Attention reads through the table** using a paged-attention / block-table kernel (FlashAttention-style paged KV), so deeper passes attend to aliased entries at normal speed.
3. Conv-state stays copy-based (it is a tiny rolling buffer). The copy-based transactional cache (Fix C) remains the reference implementation and the fallback; both must produce identical outputs.
4. Delivered with the serving work (Phase 2) and reused by the future vLLM/SGLang backend.

#### Fix I — Many-Loop Safety (deep unrolling, 16–32+ steps)
More decision points mean more chances for a premature halt.
1. **Calibrate to the sequence-level error rate**, not per check: thresholds are chosen so the probability of *any* false halt across all of a token's decision points meets the preset's recall target.
2. **Patience:** require `patience` consecutive quiet checks (default 2 when `max_passes > 8`, else 1) before halting.
3. **Check stride:** on deep unrolls, decide only every `check_every` passes (e.g. every 2–4 on Huginn), cutting both overhead and the number of chances to stop wrongly.
4. **Hard floor:** `min_passes` is always respected; patience and stride are part of `GateConfig` and calibrated per model.

#### Fix J — Batching with Mixed Depths
At larger batch sizes, tokens that stop at different passes leave the GPU with small leftover batches.
1. **Active-token compaction** (already planned) plus **depth bucketing:** group decode slots by predicted remaining depth (from the previous token's depth and stage-0 score) so batches shrink together.
2. **Continuous refill in the server:** when slots free up, admit queued requests' tokens into the next pass (prefill stays fixed-depth), keeping the GPU busy.
3. Accepted limit: at large batch sizes the GPU is compute-bound and gains are smaller than at batch 1; this is reported, not hidden.

#### Fix K — Hybrid Gate (never worse than the best cheap signal)
Whether feature novelty alone is the right signal is the main scientific risk.
1. **Hybrid score:** a tiny logistic combination of MCFG novelty (3-state, `mc_delta`), `||h_p - h_{p-1}||`, router shift, message-gate deltas, and stage-0 telemetry, fitted **once** on the calibration set against the same "still thinking" oracle labels (a few dozen weights per model; no model weights change).
2. Shipped as `mode = "hybrid"` alongside pure `mode = "mcfg"`; the research phase reports how much novelty adds on top of the cheap signals (feature ablations of the hybrid).
3. Because it includes the baselines' signals, a well-calibrated hybrid should match or beat each one on the calibration distribution; held-out evals check that this holds.

### Target Model Matrix (Covers All Major Open Looped Architectures)
| Model | Family / Core Structure | Loop Mechanism | KV Cache | Why Included |
| :--- | :--- | :--- | :--- | :--- |
| `thinkingmachines/TML-d24-varloop-research` | 26.4B MoE (3.4B active at 1 pass, 5.4B at 3, 7.4B at 5); 24 layers = 6 prelude / **12 core (layers 6–17)** / 6 coda; 128 routed experts, top-8, sigmoid router; hidden 2304, expert width 1152; softcapped SwiGLU; 20 sliding (1024) + 4 global layers (5, 11, 17, 23); 24 Q / 8 KV heads; multimodal (vision tower unused) | Each pass restarts from pre-loop states + previous-pass **messages** (rank-64 message gates on Q/K/V/MLP); `loop_num_passes` set in config at load; trained on 1–5 passes, **post-trained at 3** | **Per-pass KV + 4 conv states per layer** | Primary target; `transformers` native (`inkling2_loop`, eager attention); NVFP4/MXFP8 checkpoint (~20GB) dequantized to bf16 on load |
| `ByteDance/Ouro-1.4B-Thinking` & `Ouro-2.6B-Thinking` | 1.4B / 2.6B dense; **24 / 48 layers, whole stack looped** (no prelude/coda); hidden 2048, MHA 16 heads; SwiGLU (separate gate/up/down); sandwich RMSNorm | `total_ut_steps = 4` (config, set at load); learned exit gate `Linear(hidden, 1)` → per-step exit distribution; the HF code **runs every step anyway** and only picks which step feeds the LM head | **Per-step KV** (slot `step * L + layer`) | Dense full-stack loop + comparison vs. a **trained** exit gate made to actually skip compute; remote code, `transformers < 4.56` |
| `tomg-group-umd/huginn-0125` | 3.5B dense; 2 prelude / **4 core** / 2 coda; hidden 5280, MHA 55 heads (head_dim 96); fused gated-SiLU MLP (`fc` → gate/up halves); stored fp32, run bf16 | Step input = `adapter(concat(state, prelude_embeds))`; random truncated-normal state init; `num_steps` per call (default 32) | **Per-step KV** with native lookup strategies (`latest-m4`, `compress-s16`) | Deep unrolling (`T_max = 16–64`); ships built-in zero-shot exit criteria (`kl`, `entropy-diff`, `latent-diff`, `argmax-stability`, `cosine`) used as baselines; remote code |

*Model facts above were verified on 2026-11-29 from each model's Hugging Face card, `config.json`, and modeling code (TML: `transformers` `models/inkling2_loop`, docs page, and the Inkling 2 Mini blog). Still unverified: the first `transformers` release containing `inkling2_loop`, TML's NVFP4/MXFP8 block sizes (only matter for a native quantized path), the 2.6B Ouro modeling file, and the last ~8 KB of Huginn's exit-evaluator code.*
| Built-in `ToyLoopedTransformer` | Configurable 1-layer & 4-layer dense/MoE, SwiGLU & ReLU, seq & parallel Attn+MLP | Standard + message-passing modes | Shared & per-pass | Fast unit testing on the GPU machine, mathematical exactness checks, synthetic N-hop ablations |

**Compute:** all code runs on a remote CUDA GPU machine (e.g. RTX PRO 6000 Blackwell, 96GB; CUDA 12.8+ PyTorch build for sm_120) — nothing is run on the local Mac, which is only used for editing. Memory (verified sizes): TML varloop dequantizes to bf16 on load (~53GB of weights for 26.4B params, plus per-pass KV/conv caches) — fits the 96GB card; its card's "≥32GB" figure applies to runtimes that keep NVFP4/MXFP8 weights quantized. Huginn ~7GB in bf16; Ouro ~3–5GB. Toy-model tests also run on that GPU machine (CUDA graphs and the host-sync / overhead checks need CUDA anyway). The GPU only needs to be started once Phase 0 code exists to test; real model weights are first needed in Phase 1.

### General Wrapper & Serving (usable on any looped model, not just the three targets)

MCFG ships as a general tool: anyone with a looped / recurrent-depth model can wrap it, calibrate it, and serve it.

**Scope limit:** MCFG needs access to internal activations and control over the loop, so it only works on models **you run yourself**. Closed hosted APIs (OpenAI, Anthropic, Gemini, etc.) cannot be gated. It also only applies to **looped / recurrent-depth** models (a core block reused across passes); `wrap()` refuses standard non-looped transformers (Llama, Qwen, ...) with a clear error.

**One-line Python API:**
```python
import mcfg
gen = mcfg.wrap(model)                 # auto-detects layout → MCFGGenerator
gen.calibrate(prompts, out="calib.json")   # one-time, training-free
out = gen.generate(input_ids, preset="balanced", min_passes=1, max_passes=8)
out.telemetry                          # per-token passes, novelty, stage, FLOPs
```

**`LoopSpec` (model layout + loop dataflow, `spec.py`):**
- **Layout:** module paths for prelude / core / coda, the MLP and its `gate_proj` / `up_proj` / `down_proj` (or a fused `gate_up_proj`), MoE router + expert storage format (per-expert `Linear`s or stacked 3D tensors), how the model's own loop count is set, and cache layout (`shared` or `per_pass`).
- **Dataflow (how each pass gets its input — module paths alone can't express this):**
  - `loop_style` preset:
    - `repeat_stack` — pass `p+1` input = pass `p` output (Ouro-style full-stack loop)
    - `prelude_injected` — pass `p+1` input = `adapter(concat(prelude_out, state_p))` (Huginn-style)
    - `restart_with_messages` — each pass restarts from prelude output and receives previous-pass messages through message gates on Q/K/V/MLP (TML-varloop-style)
  - `step_fn(prelude_out, state_p, pass_idx) -> core_input` — optional user callable that overrides the preset for any model whose loop doesn't fit.
  - `init_state_fn` — how pass-1 state is initialized (e.g. Huginn's random init vs. zeros vs. prelude output).
  - `position_fn` / mask handling — positions and attention masks reused per pass, so rotary positions, sliding windows, and causal masks match the model's own forward.

**Resolution order in `wrap()`:**
1. **Built-in adapter** if the model is a known family (TML varloop, Ouro, Huginn, toy) — built-ins are specialized `LoopSpec`s plus model-specific extras (TML message-gate lookahead, Ouro native exit).
2. **Auto-detection:** find the module block reused across passes, locate a standard gate/up/down (or fused gate_up) MLP inside it, read the activation from the config (SwiGLU/GeGLU → signed 3-state, ReLU → 2-state), detect an MoE router if present, and **pick a `loop_style` preset**. Auto-detection never invents a `step_fn`.
3. **User-supplied `LoopSpec`** (including `step_fn` if no preset fits) if auto-detection fails; the error message lists exactly which fields are missing.
4. **Mandatory equivalence check on every wrap:** whatever path resolved the spec, `wrap()` runs a short fixed-depth forward with gating **off** and compares logits against the model's own `forward()` at the same pass count. If they don't match (within the dtype tolerance below), `wrap()` refuses to gate and reports the mismatch instead of silently degrading outputs. (`mcfg.wrap(..., verify=False)` skips it for repeat loads of a known-good spec.)

**Graceful fallbacks** (the active mode is always logged so users know whether they get the full speedup):

| If the model has… | MCFG uses |
| :--- | :--- |
| Standard gate/up/down MLP | Full reusable permuted snapshot (exact reuse on proceed) |
| Non-standard / unsplittable MLP | Snapshot without reuse, or `mc_delta` on hidden states |
| Shared KV cache | No carry-forward needed |
| Recognized per-pass KV/conv cache | `slice_fill` carry-forward |
| Unrecognized cache layout | `chunk_sync` halting, or full-depth KV floor (no holes ever read) |
| MoE with detectable router | Router-guided expert probing + `prev_act = 0` for new experts |
| MoE without detectable router | Dense-style snapshot over active expert outputs |

**Self-hosted API serving:**
- `mcfg serve <model> --calib calib.json --port 8000` starts an **OpenAI-compatible** FastAPI server (`/v1/chat/completions`, `/v1/completions`, streaming) around `MCFGGenerator`, so any OpenAI-client tool can use a gated model. MCFG settings (`preset`, `min_passes`, `max_passes`) are accepted as extra request fields; responses include average passes/token in a usage extension. Simple request queue + batch-size cap (good for a single GPU / demos).
- **Later roadmap (not in current phases):** native llama.cpp (GGUF) backend for looped architectures; vLLM / SGLang backend for continuous batching with ragged per-token depth and zero-copy paged-KV aliasing for carry-forward.

**CLI (`cli.py`):** `mcfg doctor` (checks GPU, CUDA, PyTorch build, `transformers` version vs. the adapter's range, disk, HF login), `mcfg init <model>` (guided setup → `mcfg.yaml`), `mcfg inspect <model>` (prints the detected `LoopSpec`, fallback modes, and auto-selected mode), `mcfg calibrate <model>`, `mcfg serve <model>`, `mcfg export`, `mcfg mcp`.

**Two setup paths — agent (preferred) or manual — on the same CLI:**
- **Agent setup (preferred):** the user tells their own coding agent (Claude Code, Devin, Cursor, …) to "set up MCFG for my model". Supported by:
  - `--json` on every command (machine-readable output with a fixed schema) and `--yes` (no interactive prompts);
  - **stable error codes with a suggested next action** (e.g. `AUTODETECT_FAILED: missing step_fn`, `TRANSFORMERS_VERSION: adapter needs <4.56`, `EQUIVALENCE_MISMATCH: max logit diff … at pass 2`);
  - **`AGENTS.md`** in the repo and package: a short step-by-step recipe for agents (doctor → inspect → write `LoopSpec`/`step_fn` if needed → equivalence check → calibrate → serve) with how to read each error code;
  - a ready-made **agent skill file (`SKILL.md`)** users can install into their agent;
  - an optional **MCP server (`mcfg mcp`)** exposing `doctor`, `inspect`, `calibrate`, `serve`, `status`, `telemetry` tools.
  - The agent's biggest value is writing a custom `LoopSpec` / `step_fn` for models auto-detection can't handle (reading the model's code); the **mandatory equivalence check** makes this safe — a wrong `step_fn` is rejected with a mismatch report the agent can fix and retry.
- **Manual setup:** `pip install "mcfg[serve]"` → `mcfg doctor` → `mcfg init <model>` (interactive: download, show detected spec, run equivalence check, choose preset, calibrate or use bundled calibration, write `mcfg.yaml`) → `mcfg serve --config mcfg.yaml`; or `mcfg.wrap(model)` directly in Python.
- **Guardrails for unattended (agent) runs:** `--yes` never downloads large weights, binds a non-local address, or starts long calibration unless the matching flag is passed (`--allow-download`, `--host 0.0.0.0`, `--calibrate`); every choice the agent made (spec, preset, auto-selected mode, fallbacks) is recorded in `mcfg.yaml` for the user to review.

---

## 2. Repository Structure & Architecture

Create the standalone Python package + evaluation suite at the repository root:

```
MCFG/
├── pyproject.toml                  # uv/pip config: torch, transformers (loose range; each adapter declares its own supported range, per-model `uv` envs — Fix M), accelerate, datasets, pytest, matplotlib; [serve] extra: fastapi, uvicorn; `mcfg` console script
├── README.md                       # Setup (agent or manual), quickstart, supported models
├── AGENTS.md                       # Step-by-step setup recipe for coding agents + error-code guide
├── SKILL.md                        # Installable agent skill for MCFG setup
├── src/mcfg/
│   ├── __init__.py
│   ├── config.py                   # GateConfig (mode, activation_kind=auto, alpha=0.5, sample_frac, defensive_ratio, gate_prefill, presets, kv_policy)
│   ├── calibration.py              # Offline leverage-score + per-layer RMS + asymmetric (tau_low, tau_high, tau_mid) calibrator
│   ├── permutation.py              # Offline importance-ordered MLP weight permuter (32-aligned) + split prefix/suffix matmul helpers
│   ├── gate.py                     # MCFeatureGate: reusable snapshot, 2-stage cascade, activation-aware union/prev, mc_delta, MoE new-expert handling, router, msg
│   ├── kv_paged.py                 # Paged/indexed per-pass KV: one physical copy + per-pass block tables, paged-attention reads (Fix H)
│   ├── kernels/
│   │   └── gate_fused.py           # Fused Triton gate kernel: snapshot prefix matmul + SwiGLU + firing/mc_delta + threshold → halt mask (Fix F)
│   ├── kv_carry.py                 # Universal per-pass KV & conv-state carry-forward (slice fill + chunk-sync helper)
│   ├── baselines.py                # Fixed-depth, hidden-delta, coda/LM-head confidence, logit-KL, linear probe, Ouro native exit
│   ├── wrapper.py                  # Drop-in MCFGGenerator wrapper for HF generate() + active-token compaction + telemetry
│   ├── api.py                      # mcfg.wrap(model, spec=None) entry point: built-in lookup → auto-detect → user LoopSpec
│   ├── spec.py                     # LoopSpec dataclass + auto-detection (reused core block, gate/up/down MLP, activation, router, cache layout)
│   ├── server.py                   # OpenAI-compatible FastAPI server (/v1/chat/completions, /v1/completions, streaming) around MCFGGenerator
│   ├── cli.py                      # `mcfg doctor | init | inspect | calibrate | serve | export | mcp` (--json, --yes, stable error codes)
│   ├── automode.py                 # Never-worse mode selection per model & batch bucket (Fix L)
│   ├── mcp_server.py               # Optional MCP server exposing setup/serve/telemetry tools
│   ├── quant/
│   │   ├── gptq.py                 # GPTQ: column permute for gate/up, unpack→permute→repack + g_idx for down, split prefix/suffix quantized modules, export
│   │   └── gguf.py                 # GGUF: HF dequantized load path, block-safe row permute, requantize fallback for down, permute-then-quantize export
│   └── adapters/
│       ├── __init__.py             # Registry & BaseLoopedAdapter protocol
│       ├── base.py                 # Hooks: activation_kind, run_prelude, msg_lookahead, run_entry_snapshot, run_mid_snapshot, finish_pass, run_coda
│       ├── generic.py              # GenericLoopedAdapter built from a LoopSpec, with graceful fallbacks (no-reuse snapshot, chunk_sync, full-depth KV floor)
│       ├── toy.py                  # Configurable dense/MoE looped transformer (SwiGLU & ReLU, 1-layer & multi-layer)
│       ├── inkling_varloop.py      # Adapter for thinkingmachines/TML-d24-varloop-research (Layer-6 snapshot + 12-layer msg lookahead)
│       ├── ouro.py                 # Adapter for ByteDance/Ouro-1.4B-Thinking & Ouro-2.6B-Thinking
│       └── huginn.py               # Adapter for tomg-group-umd/huginn-0125
├── evals/
│   ├── tasks/
│   │   ├── nhop_lookup.py          # Synthetic 1..5-table N-hop lookup generator & exact-match scorer
│   │   ├── cot_math.py             # GSM8K & MATH-500 CoT runner + answer extractor
│   │   ├── factual_code.py         # Non-reasoning factual recall & short code completion benchmarks
│   │   └── wikitext.py             # WikiText-103 sliding perplexity evaluator
│   ├── run_kv_sanity.py            # Checkpoint 1: per-pass KV/conv carry-forward vs. chunk-sync on TML-d24-varloop-research
│   ├── run_pilot.py                # Checkpoint 2: exact (r=1.0) & importance vs. uniform vs. all baselines
│   ├── run_sweep.py                # Checkpoint 3: Pareto sweep (r, presets, signed 3-state vs mc_delta, 1- vs 2-stage, decode-only vs prefill+decode) + latency
│   └── plot_results.py             # Pareto curves (accuracy vs active params / FLOPs / ms/tok) & token depth heatmaps
└── tests/
    ├── test_permutation.py         # Permuted split-MLP matches unmodified MLP (fp32 <1e-5, bf16 documented tolerance); separate/fused gate_up, stacked MoE experts, down_proj columns
    ├── test_equivalence.py         # Wrapper at fixed depth, gating OFF == model's own forward() (logits), for every adapter and every loop_style preset
    ├── test_cache_rollback.py      # Halt after entry/mid snapshot overwrites half-written KV/conv entries; commit/rollback keeps every layer's cache consistent
    ├── test_calibration.py         # Verifies leverage-score ordering, RMS, & asymmetric threshold calibration
    ├── test_gate_reuse.py          # Verifies proceed-path (1-stage & 2-stage), MoE new-expert handling, & signed/unsigned dispatch
    ├── test_kv_carry.py            # Verifies per-pass KV/conv slice carry-forward shapes & causal masking
    ├── test_adapters_toy.py        # End-to-end generate() + telemetry tests on ToyLoopedTransformer
    ├── test_spec_autodetect.py     # Auto-detection finds the right LoopSpec on toy variants; clear error on non-looped models
    ├── test_generic_adapter.py     # mcfg.wrap(toy) via generic path matches built-in toy adapter; each fallback mode triggers & is logged
    ├── test_server.py              # OpenAI-compatible endpoints (non-streaming + streaming) on a toy model
    ├── test_quant_gptq.py          # GPTQ permute/repack + split modules reproduce the unpermuted quantized model's outputs
    ├── test_quant_gguf.py          # GGUF load path works; row permute exact; down requantize error measured; export round-trips
    ├── test_fused_gate.py          # Triton gate kernel matches the PyTorch reference (scores, halt mask) across dtypes and shapes
    ├── test_device_loop.py         # Conditional/while-node CUDA graph loop: zero host read-backs per step; outputs match the Fix D loop
    ├── test_stage0.py              # Stage-0 halts skip attention + snapshot; tau_0 respects the recall target; disabled when unsafe
    ├── test_kv_paged.py            # Paged/indexed KV gives identical outputs to the copy-based cache; no per-pass memory growth for halted tokens
    ├── test_many_loop.py           # Patience + check_every + sequence-level calibration on deep unrolls; min_passes always respected
    ├── test_hybrid_gate.py         # Hybrid fit is deterministic, uses no model-weight changes, and matches/beats each input signal on calibration data
    ├── test_auto_mode.py           # Auto-selector picks `off` when gating can't win; respects safe pass range; switches carry-forward fallback
    ├── test_cli_agent.py           # --json schema, --yes never prompts, guardrail flags, error codes; scripted agent setup of the toy model
    └── test_host_sync.py           # Decode loop performs at most one host read-back per pass (counted via a sync hook); telemetry copied once
benchmarks/
└── bench_overhead.py               # Wrapper (gating OFF) vs. model's own generate() at same fixed depth — ms/token, must be <= 5% at batch 1
```

---

## 3. Implementation Steps (Wrapper First, Then Quantized Formats, Then Research)

**Priority order:** the wrapper is the deliverable. Phases 0–2 build and ship a working `mcfg.wrap()` / `mcfg serve` on real looped models. Phase 3 adds quantized formats (GPTQ, GGUF). Phase 4 is the research (baselines, checkpoints, sweeps, plots), done after the wrapper is usable.

### Phase 0: Core Engine on the Toy Model
1. Initialize `pyproject.toml` and core modules (`config.py`, `calibration.py`, `permutation.py`, `gate.py`, `kv_carry.py`, `adapters/base.py`, `adapters/toy.py`).
2. Implement **offline calibration** (`calibration.py`): per-layer RMS (`alpha = 0.5`), pass-sensitivity leverage scores, per-expert `N_min` token budget with shrunk sentinel mixing, cost-aware asymmetric `(tau_0, tau_low, tau_high, tau_mid)` calibrated to the **sequence-level** false-halt rate with `patience` / `check_every` (Fix I), and the hybrid-gate logistic fit (Fix K) for `conservative` / `balanced` / `fast` presets on held-out calibration prompts.
3. Implement **importance-ordered MLP permutation** (`permutation.py`): dense and MoE, 32-aligned, separate and fused `gate_up_proj`, stacked 3D expert tensors, matching `down_proj` columns, exact split `forward_prefix(x, k)` + `forward_suffix(x, k)`, dtype-aware tolerances (Fix E).
4. Implement `MCFeatureGate` (`gate.py`): signed 3-state vs. 2-state dispatch, MoE new-expert handling (`prev_act = 0` + output-space `mc_delta`), `mc_union` / `mc_prev` / `mc_delta`, `router_novelty`, `msg_lookahead`, free pass-`p` telemetry, **stage-0 pre-check** (Fix G), 1-stage & 2-stage cascade, `mode = "mcfg" | "hybrid"` (Fix K), patience / check stride (Fix I), per-decision-path FLOPs accounting (`halt@stage0`, `halt@entry`, `proceed@entry`, `halt@mid`, `proceed@mid`).
5. Toy adapter **fixed-depth path first**: pass `test_equivalence.py` (gating OFF == toy's own forward) for all three `loop_style` presets before any gating runs through it.
6. `kv_carry.py` as a **transactional per-pass cache** (static buffers, staging, `commit()` / `rollback_and_carry()`, conv-state scratch copy); pass `test_cache_rollback.py`.
7. `wrapper.py` (`MCFGGenerator`): decode loop with `[min_passes, max_passes]`, `gate_prefill=False`, active-token compaction, on-GPU decisions and telemetry (≤ 1 host read-back per pass), CUDA-graph / `torch.compile` hooks, then the **fully on-GPU loop** with CUDA graph conditional/while nodes and the **fused Triton gate kernel** (Fix F), each checked against the plain-PyTorch reference path.
8. **General path:** `spec.py` (`LoopSpec` layout + dataflow, auto-detection), `adapters/generic.py` (fallback modes), `api.py` (`mcfg.wrap()` with mandatory on-wrap equivalence check).
9. Run `uv run pytest tests/` and `benchmarks/bench_overhead.py` (toy) on the GPU machine.

**Done when:** all toy tests pass on CUDA and `mcfg.wrap(toy_model).generate()` gates correctly with full telemetry.

### Phase 1: Wrapper on the Real Models (TML varloop, Ouro, Huginn)
0. **Architecture verification — done 2026-11-29** (see the Target Model Matrix). Remaining before coding each adapter: confirm the first `transformers` release with `inkling2_loop` when creating `env-tml`, read the 2.6B Ouro modeling file, and read the tail of Huginn's exit-evaluator code. Set up the per-model environments (Fix M).
1. **`adapters/inkling_varloop.py`** (`loop_style = restart_with_messages`, text-only path of `Inkling2LoopForConditionalGeneration`): drive passes ourselves (the model's `loop_num_passes` is fixed at load, so the adapter loads with `max_passes` and runs fewer when gating); message + message-gate lookahead for all 12 core layers; Layer-6 (sliding) entry snapshot over the routed experts' fused `gate_up_proj` slices with sigmoid-router shift; signed 3-state firing on the softcapped-SwiGLU output; optional Layer-12 mid-core check (a block-attention-residual boundary); per-pass KV + all 4 conv states via the transactional cache (incl. snapshot-layer rollback, dynamic short conv on global layers); default safe range `min_passes = 3`, `max_passes = 5` (Fix L.3); optional SDPA/Flash path (Fix N).
2. **`adapters/ouro.py`** (`loop_style = repeat_stack`, whole 24/48-layer stack per step, `env-ouro`): entry-layer snapshot, mid-stack check at layer `L // 2`, per-step KV carry-forward on `UniversalTransformerCache`, and the learned exit gate (`sigmoid` of `early_exit_gate`) wired to **actually stop** computing — as a baseline and as a hybrid-gate input.
3. **`adapters/huginn.py`** (`loop_style = prelude_injected`: `adapter(concat(state, embeds))`, truncated-normal `init_state_fn`): Layer-0 core snapshot over the fused `fc` halves, Layer-2 check, deep unrolling (`T_max = 16–64`), native `latest-m4` cache lookup for carry-forward, and Huginn's built-in exit criteria exposed as baselines.
4. **Per-adapter acceptance, before any gating:** `test_equivalence.py` vs. the model's own forward at each pass count (bf16 tolerance + greedy-token match), and `bench_overhead.py` `<= 5%` fixed-depth overhead at batch 1 (else fix engineering, or record and use the `chunk_sync` fallback, Fix D.5). Then measure per-decision overhead with the fully on-GPU loop + fused kernel (Fix F) on each model.
   - Huginn: calibrate `patience` and `check_every` for deep unrolling (Fix I). TML: wire message-gate lookahead + router shift into stage 0 (Fix G).
5. **Calibrate each model** (`balanced` / `conservative` / `fast`) and ship the calibration files with the package.
6. **Gated-output smoke check** (acceptance, not research): on a small fixed prompt set, gated generation with each preset produces coherent output, perplexity stays within a set margin of fixed full depth, and KV carry-forward / rollback produces no cache errors. Also report **average passes/token and perplexity vs. full depth** (`balanced`, plus `hybrid` mode) as a quick read on whether gating saves anything before Phases 2–3 are polished. (The full quality study is Checkpoint 1 in Phase 4.)
7. Run `mcfg.wrap()` auto-detection on all three models: it must resolve to the built-in adapters, and the generic path alone must reach a working, logged fallback mode on each.

**Done when:** `mcfg.wrap(model).generate()` works with gating on all three real models, passes equivalence + overhead + smoke checks.

### Phase 2: Ship the Wrapper (Serving, CLI, Packaging)
0. **Paged / indexed KV cache** (`kv_paged.py`, Fix H): one physical copy per entry + per-pass block tables, paged-attention reads; must match the copy-based cache's outputs exactly; used by the server.
1. `server.py`: OpenAI-compatible FastAPI server (`/v1/chat/completions`, `/v1/completions`, streaming), MCFG request fields (`preset`, `min_passes`, `max_passes`), passes/token in a usage extension, request queue + batch-size cap, **depth bucketing and continuous refill** of freed decode slots (Fix J).
2. `cli.py`: `mcfg doctor | init | inspect | calibrate | serve | export | mcp`, all with `--json` / `--yes` and stable error codes.
2a. **Agent setup path:** `AGENTS.md`, `SKILL.md`, and the optional `mcfg mcp` server; an end-to-end test where a scripted agent session sets up the toy model and a real model using only `--json` output and error codes.
2b. **Never-worse auto mode selection** (Fix L) wired into calibration, `mcfg.yaml`, `inspect`, and the server.
3. Packaging: pip-installable package with `[serve]` extra, bundled calibration files for the three models, README quickstart (wrap / calibrate / generate / serve), examples for writing a custom `LoopSpec` + `step_fn`, clear error messages for unsupported (non-looped) models.
4. Telemetry export (JSON/CSV per request) so users can see passes used and savings.

**Done when:** a fresh GPU machine can `pip install`, run `mcfg serve <model>`, and use it from any OpenAI client.

### Phase 3: Quantized Formats (GPTQ, GGUF)
Guiding rule: **permute before quantizing whenever possible** — `mcfg export` permutes the full-precision model, then quantizes it, so the quantized model is exactly the quantization of the permuted model and the snapshot slice stays contiguous with no repacking. Pre-quantized checkpoints from others are handled as below.

1. **GPTQ** (`quant/gptq.py`):
   - **`gate_proj` / `up_proj`** (hidden units = output columns): permuting columns of `qweight`, `scales`, `qzeros` is exact and cheap.
   - **`down_proj`** (hidden units = input rows, packed 8-per-int32 and grouped): unpack → permute rows → repack, with `g_idx` permuted to match (act-order-style), which is exact in integer space.
   - **Prefix/suffix split:** at load, split each quantized linear into two quantized modules (`0:k` and `k:`), so each runs as a normal dense GPTQ kernel; `k` is rounded to the group size (typically 128) when `g_idx` is not available.
   - Verify supported kernels (e.g. ExLlama/Marlin-class) handle the split modules; fall back to the no-reuse snapshot if a kernel can't.
   - `mcfg export --format gptq`: permute in full precision, then run GPTQ quantization (calibrated on the same held-out prompt pool).
2. **GGUF** (`quant/gguf.py`):
   - **Path A (Python / HF):** load GGUF through `transformers` (`gguf_file=`), which dequantizes to bf16/fp16 — everything works unchanged, but with no memory savings. Supported first.
   - **Pre-quantized GGUF files:** permuting `gate`/`up` rows moves whole quant blocks (exact); `down_proj` input permutation breaks blocks, so it needs dequantize → permute → requantize (small error, measured and logged) or the no-reuse snapshot fallback.
   - `mcfg export --format gguf`: permute in full precision, then quantize to GGUF (exact w.r.t. the permuted model).
   - **Path B (native llama.cpp backend):** llama.cpp would need graph support for each looped architecture plus MCFG's gate; out of scope for this phase, listed on the roadmap.
3. **Calibrate on the quantized model itself** (thresholds and sentinels shift under quantization); ship per-format calibration files.
4. Rerun the Phase 1 acceptance checks (equivalence vs. the quantized model's own forward, overhead, smoke) for every supported format.

**Done when:** `mcfg.wrap()` works on GPTQ and GGUF (Path A) versions of the models, with exported permuted checkpoints passing acceptance checks.

### Phase 4: Research (Baselines, Checkpoints, Sweeps, Plots)
1. `baselines.py`: fixed depth, coda confidence, `||h_t - h_{t-1}||`, logit KL / Huginn-style zero-shot KL exit, linear halting probe, Ouro's learned exit gate — all through the same wrapper/cache/graph machinery.
2. **Checkpoint 1 (`evals/run_kv_sanity.py`):** randomly halt 0% / 25% / 50% of decode tokens at pass 1 or 2 on TML varloop; compare `slice_fill` vs. `chunk_sync` on N-hop lookup, factual recall, GSM8K CoT, WikiText-103.
3. **Checkpoint 2 (`evals/run_pilot.py`):** exact (`r = 1.0`) vs. importance (`r = 0.10`) vs. uniform (`r = 0.10`) across `mc_union` / `mc_prev` / `mc_delta`, plus the **hybrid gate and its feature ablations** (how much novelty adds over the cheap signals, Fix K) and stage-0-only, against all baselines, on reasoning and non-reasoning tasks, across all three models.
4. **Checkpoint 3 (`evals/run_sweep.py`):** sweep `r in {0.05, 0.10, 0.25, 0.50, 1.0}`, presets, 3-state vs. unsigned vs. `mc_delta`, 1- vs. 2-stage, decode-only vs. prefill+decode, stage 0 on/off, `patience` / `check_every` on deep unrolls, batch 1 vs. 8 with and without depth bucketing, copy vs. paged KV (memory), plus full-precision vs. GPTQ vs. GGUF; FLOPs per decision path and ms/token at batch 1 and 8 (latency only where overhead `<= 5%`).
5. `evals/plot_results.py`: Pareto frontiers, importance-vs-uniform recall curves, per-token depth heatmaps.

---

## 4. Verification Plan

### Local Automated Tests (`uv run pytest tests/`)
- `test_permutation.py`: Importance-permuted split SwiGLU/MLP (dense & MoE, 32-aligned; separate & fused `gate_up_proj`; stacked expert tensors; matching `down_proj` columns) matches unmodified forward pass (fp32 `atol=1e-5`; bf16 relative error `<= 1e-2` + greedy-token match).
- `test_equivalence.py`: For every adapter and every `loop_style` preset, the wrapper at fixed depth with gating OFF reproduces the model's own `forward()` logits at each pass count; a deliberately wrong `step_fn` is caught by `wrap()`'s on-wrap check.
- `test_cache_rollback.py`: Halting after the entry snapshot or after the mid-core check leaves no half-written KV/conv entries in pass `k+1` (they equal the carried-forward pass-`k` values); proceed commits staged entries; output with forced-proceed equals the no-gating run.
- `test_fused_gate.py`: Fused Triton gate kernel matches the plain-PyTorch reference (novelty scores within dtype tolerance, identical halt masks).
- `test_device_loop.py`: The conditional/while-node graph loop performs zero host read-backs per decode step and produces the same tokens as the Fix D loop.
- `test_stage0.py`: Stage-0 halts run no attention and no snapshot (verified by FLOPs telemetry); `tau_0` meets the preset's recall target on calibration data; stage 0 auto-disables when it can't halt safely.
- `test_kv_paged.py`: Paged/indexed KV produces outputs identical to the copy-based transactional cache, and halted tokens add no per-pass physical KV entries.
- `test_many_loop.py`: With `max_passes = 32`, patience and `check_every` behave as configured, sequence-level calibration meets its target, and `min_passes` is never violated.
- `test_hybrid_gate.py`: Hybrid logistic fit is deterministic, changes no model weights, and matches or beats each individual input signal on the calibration set.
- `test_auto_mode.py`: When gating can't beat full depth on speed at the quality target, the selected mode is `off`; TML defaults to `min_passes = 3`; failing carry-forward quality switches to `chunk_sync` / KV floor; the choice is reported in `inspect` and `mcfg.yaml`.
- `test_cli_agent.py`: Every command's `--json` output matches its schema; `--yes` never prompts and never downloads, binds a public address, or calibrates without the matching flag; error codes are stable; a scripted agent session completes setup of the toy model from `AGENTS.md` steps alone.
- `test_host_sync.py`: Decode loop does at most one host read-back per pass and copies telemetry once per `generate()`.
- `test_calibration.py` (addition): Every MoE expert reaches `N_min` calibration tokens or gets shrunk sentinel mixing; cost-aware band collapses to 1-stage when escalation doesn't pay off.
- `test_calibration.py`: Mixed-domain calibration produces valid sentinel+random packing, per-layer RMS, and asymmetric `(tau_low, tau_high, tau_mid)` cutoffs.
- `test_gate_reuse.py`: Forced-proceed (1-stage & 2-stage) matches unmodified looped forward pass exactly; signed 3-state activates only on signed MLPs (SwiGLU/GeGLU) while ReLU uses 2-state; newly routed MoE experts register cleanly with `prev_act = 0`; forced-halt logs exact snapshot overhead.
- `test_kv_carry.py`: Per-pass KV/conv carry-forward preserves shapes, causal masks, and exact equivalence when no token halts early.
- `test_adapters_toy.py`: End-to-end `MCFGGenerator.generate()` obeys `[min_passes, max_passes]` and records full telemetry.
- `test_spec_autodetect.py`: Auto-detection recovers the correct `LoopSpec` on toy variants (dense/MoE, SwiGLU/ReLU, shared/per-pass cache) and raises a clear error on a non-looped model.
- `test_generic_adapter.py`: `mcfg.wrap(toy)` through the generic path matches the built-in toy adapter's outputs and telemetry; each fallback mode (no-reuse snapshot, `chunk_sync`, full-depth KV floor, no-router MoE) triggers when expected and is logged.
- `test_quant_gptq.py`: On a toy model quantized with GPTQ, column permutation (gate/up) and unpack→permute→repack with `g_idx` (down) reproduce the unpermuted quantized model's outputs; split prefix/suffix quantized modules sum to the full module; `mcfg export --format gptq` output passes the equivalence check.
- `test_quant_gguf.py`: GGUF loads through the HF dequantized path and passes equivalence; gate/up row permutation on quantized blocks is exact; down requantization error is measured and logged; `mcfg export --format gguf` round-trips.
- `test_server.py`: OpenAI-compatible `/v1/chat/completions` and `/v1/completions` (non-streaming + streaming) work on a toy model and report passes/token.

### Empirical Go/No-Go Checkpoints
- [ ] **Checkpoint 1 (`run_kv_sanity.py`):** KV carry-forward (or `chunk_sync`) preserves `TML-d24-varloop-research` quality on both reasoning and non-reasoning tasks when tokens halt early.
- [ ] **Checkpoint 2 (`run_pilot.py`):** Defensive importance-sampled MCFG beats uniform Monte Carlo and `||h_t - h_{t-1}||`, and approaches coda-confidence accuracy at `<15%` probe overhead across `TML-d24-varloop-research`, `Ouro`, and `Huginn`.
- [ ] **Checkpoint 3 (`run_sweep.py`):** Real wall-clock latency (`ms/token`) and FLOP Pareto win across reasoning and general workloads on at least two distinct looped model families.
- [ ] **General-wrapper check:** `mcfg.wrap()` + `mcfg serve` work out of the box on all three real models, and the generic (non-built-in) path reaches a working, logged fallback mode on each.
- [ ] **Wrapper acceptance (Phase 1):** equivalence + overhead + gated-output smoke checks pass on all three real models.
- [ ] **On-GPU loop check (Phase 1):** with Fix F, per-decision overhead is close to the snapshot's own compute on every model (reported per model).
- [ ] **Paged-KV check (Phase 2):** paged cache matches copy-based outputs and removes per-pass memory growth for halted tokens.
- [ ] **Quantized acceptance (Phase 3):** the same checks pass on GPTQ and GGUF (HF path) versions.
- [ ] **Overhead gate (before Checkpoint 3 on each model):** `bench_overhead.py` shows wrapper fixed-depth overhead `<= 5%` ms/token at batch 1 vs. the model's own `generate()`.

## 5. Risks

### Handled by design (no longer open risks)
1. **Model facts** — verified on 2026-11-29 from cards, configs, and modeling code; the plan was corrected (per-pass caches on all three models, TML's message mechanism, softcapped SwiGLU, stacked/fused expert tensors, Ouro's exit gate not skipping compute, Huginn's native cache strategies and exit criteria, bf16 dequantization on load, incompatible `transformers` requirements). The few remaining unverified details are listed under the model matrix and only affect later steps.
2. **Carry-forward hurting quality** — measured at calibration; the auto-selector (Fix L.4) switches the model to `chunk_sync` or a full-depth KV floor if it fails the quality target. Users never get an unreported quality loss.
3. **Small-model overhead** — Fixes D and F minimize it, and Fix L picks `off` or `chunk_sync` if gating doesn't pay for itself: worst case is "no speedup", never "slower".
4. **Large-batch gains** — Fix J reduces the loss, and Fix L chooses the best mode per batch-size bucket (falling back to full depth).
5. **Strong baselines** — the hybrid gate (Fix K) includes their signals, and Fix L ships whichever mode wins per model, so users always get the best available gate.
6. **TML pass counts below 3** — gated only within the post-trained-safe range (`3..5`) by default; lower counts are opt-in and calibration-checked (Fix L.3).
7. **Conflicting `transformers` versions** — per-model environments (Fix M).
8. **Slow reference implementations** — optional SDPA/Flash paths + reporting against two references (Fix N).

### Open research questions (cannot be designed away — they are what the research measures)
1. **Is feature novelty a better halting signal than cheap ones?** Checkpoint 2 answers this; every outcome is reportable (new method / hybrid with small novelty gain / clear negative result), and the shipped wrapper is unaffected.
2. **Do tokens settle early?** If a model genuinely needs most of its passes for most tokens, no training-free gate can save much; this is a property of the model's training and sets the ceiling on savings (the wrapper reports it honestly).
3. **How far below its trained pass count can TML be gated per token?** Whole-sequence evals on the card degrade at 1–2 passes, but per-token halting is untested; Checkpoint 1 measures it.

## 6. Implementation Status & Deviations (updated 2026-11-29)

**Built and tested** (toy suite + real-model suites on the RTX PRO 6000):
- Core: `PassKVCache` (+ `IndexedPassKVCache`, Fix H), split MLP (dense / fused / stacked MoE), gate scores (ternary / binary / union / delta / router), cascade (stage 0 → entry → mid), patience / stride, chunk mode, `gate_prefill` ablation, random-halt mode (Checkpoint 1), streaming calibration (leverage → permutation → simulation-based thresholds, hybrid logistic gate), "never worse" auto mode (searches modes × threshold sets per batch size).
- Speed (Fix D/F): CUDA-graph replay of batch-1 decode (per layer range / snapshot / finish / scoring function), Triton fused gate kernel, Triton expert-indexed GEMV for decode MoE (graph-safe; `torch._grouped_mm` is not graph-capturable on this build). Fixed-depth wrapper vs each model's own `generate()`: TML 29 vs 216 ms/token, Ouro-1.4B 23 vs 64, Huginn 100 vs 106 (32 steps).
- Adapters: Huginn, Ouro (1.4B / 2.6B), TML varloop. All pass equivalence (fp32 ~1e-6 relative; TML bf16 within its own decode noise floor).
- Product: `mcfg.wrap()`, `LoopSpec` + generic adapter, error codes, CLI (`doctor | init | inspect | calibrate | serve | export | mcp`, `--json`, `--yes`, guardrails), OpenAI-compatible server (streaming, micro-batching, `usage.mcfg`), MCP stdio server, `AGENTS.md` / `SKILL.md`, bundled calibrations, clean `pip install` verified.
- Quantized: GPTQ (real GPTQ quantizer with Hessians captured at `F.linear`, `QuantLinear`, exact permutation of packed weights incl. `g_idx`), GGUF (Q8_0 / Q4_0 export, dequantizing loader, row-exact / column-requantize permutation rules).

**Deviations from the plan (and why):**
- CUDA graph *conditional nodes* (fully device-side loop) were not used: decisions read back one flag per decision point; everything else is graph-replayed. Per-decision overhead still dominates on Ouro-1.4B (auto mode then picks `off` at batch 1), while Huginn's deep unroll shows the intended win.
- Chunk mode means "decide once per chunk of decode steps, reuse that depth" (overhead fallback); cache holes are still handled by carry-forward, since per-token halting always creates them.
- Paged KV (Fix H) is pointer-based gather over a row pool rather than a FlashAttention block-table kernel; it removes the per-pass memory growth but adds a gather on read, so it is opt-in (`kv_storage="indexed"`) and not used with CUDA graphs.
- Continuous refill / depth bucketing in the server (Fix J) is reduced to micro-batching of simultaneous requests + active-token compaction; true continuous batching is left to the future vLLM/SGLang backend.
- GGUF "path A" via `transformers` is unavailable (it does not support these architectures); our own GGUF reader/writer replaces it. llama.cpp cannot run these loops (path B stays on the roadmap).
- GPTQ export is for dense models (Huginn, Ouro, toy); TML varloop already ships NVFP4/MXFP8 experts as stacked tensors, so re-quantizing it with GPTQ is refused with a clear message.
- Huginn's / Ouro's own `generate()` need different `transformers` versions than our adapters (4.53 / 4.57 vs 4.54); separate baseline-only environments are used for the speed baselines.
