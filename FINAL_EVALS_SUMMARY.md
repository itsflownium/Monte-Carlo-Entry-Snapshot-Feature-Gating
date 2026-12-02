# Final ASH evaluations

Gating reduced average passes on every model. HumanEval improved on Huginn and TML, while GSM8K improved on Ouro-2.6B. Only Inkling used the fastest rejected gate for comparison. Its deployed auto choice remained full depth at batches one and eight.

GSM and HE denote GSM8K and HumanEval. Timing is wall-clock milliseconds per batch decode step. Some accuracy runs shared the GPU. Use the separate interleaved re-timings for latency comparisons.

| Model | Mode | GSM8K | HumanEval pass@1 | Passes GSM / HE | ms/step GSM / HE |
|---|---|---:|---:|---:|---:|
| Ouro-1.4B-Thinking | full | 49/64 (76.6%) | 23/32 (71.9%) | 4.00 / 4.00 | 164.3 / 158.3 |
| Ouro-1.4B-Thinking | gated | 47/64 (73.4%) | 19/32 (59.4%) | 2.99 / 2.93 | 138.0 / 142.5 |
| huginn-0125 | full | 9/64 (14.1%) | 15/32 (46.9%) | 32.00 / 32.00 | 153.6 / 159.2 |
| huginn-0125 | gated | 8/64 (12.5%) | 17/32 (53.1%) | 16.86 / 11.91 | 122.2 / 126.6 |
| Ouro-2.6B-Thinking | full | 49/64 (76.6%) | 23/32 (71.9%) | 4.00 / 4.00 | 252.3 / 278.0 |
| Ouro-2.6B-Thinking | gated | 51/64 (79.7%) | 21/32 (65.6%) | 3.59 / 3.35 | 334.6 / 326.3 |
| Inkling-2-Mini | full | 48/64 (75.0%) | 29/32 (90.6%) | 3.00 / 3.00 | 267.2 / 260.2 |
| Inkling-2-Mini | gated | 43/64 (67.2%) | 28/32 (87.5%) | 2.96 / 2.89 | 273.6 / 264.4 |
| TML-d24-varloop-research | full | 59/64 (92.2%) | 29/32 (90.6%) | 5.00 / 5.00 | 411.6 / 391.4 |
| TML-d24-varloop-research | gated | 58/64 (90.6%) | 30/32 (93.8%) | 4.42 / 4.61 | 423.9 / 421.1 |

| Model | Batch | Selection | Mode | Preset | KV | Chunk | Mid | Stage 0 |
|---|---:|---|---|---|---|---:|---|---|
| Ouro-1.4B-Thinking | 8 | `auto_choice` | ash | fast | fill | 4 | True | True |
| huginn-0125 | 8 | `auto_choice` | ash | fast | fill | 4 | True | True |
| Ouro-2.6B-Thinking | 8 | `auto_choice` | ash | fast | fill | 1 | False | False |
| Inkling-2-Mini | 8 | `not_deployed_fastest` | ash | conservative | fill | 1 | False | False |
| TML-d24-varloop-research | 8 | `auto_choice` | ash | fast | fill | 4 | True | True |

| Model | Batch | Median full / gated ms | Decode rate | Latency reduction | Pass reduction |
|---|---:|---:|---:|---:|---:|
| Ouro-2.6B-Thinking | 1 | 45.0 / 37.5 | 1.20× | 16.7% | 28.0% |
| Ouro-2.6B-Thinking | 8 | 236.0 / 213.8 | 1.10× | 9.4% | 13.7% |
| Ouro-1.4B-Thinking | 1 | 22.8 / 19.6 | 1.16× | 14.1% | 21.8% |
| Ouro-1.4B-Thinking | 8 | 113.9 / 90.6 | 1.26× | 20.4% | 21.8% |

## Run notes

- Both environments used Python 3.12 and CUDA Torch 2.14.1. Installing the Python 3.12 development headers fixed Triton's driver compilation. Both environments passed the driver check.
- The launchers needed execute permission. The main lane now stops on failure and recognizes the empty Inkling completion marker. Both lanes check for a valid result containing `identical_outputs`. The main lane waits on the core lock before retrying core models, preventing duplicate runs and premature completion. A temporary two-lane fixture exercised failure, retry and resume.
- Huginn ran out of memory alongside Inkling and completed on its own at batch eight. Its successful run took 13 minutes 56 seconds.
- TML's tokenizer exposed a chat template despite the raw-prompt protocol for that base model. The evaluator now explicitly uses raw HumanEval prompts for TML and Huginn. The incorrect TML partial run was archived and excluded. A two-problem smoke test passed before the full batch-eight rerun. The base-model budget was 320 tokens and the chat-model budget was 1,536.
- All five saved comparisons used identical prompts and scoring for the two configurations. Each included 64 GSM8K and 32 HumanEval problems. The earlier Ouro re-timings and updated Inkling calibration were carried forward.
