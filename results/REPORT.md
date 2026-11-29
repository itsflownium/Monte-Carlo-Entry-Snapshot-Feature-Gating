# MCFG results

## Decode speed (batch 1, ms/token)

| model | own generate() | MCFG fixed depth | best gated | gated mode | auto-mode choice |
|---|---|---|---|---|---|
| Inkling-2-Mini | 224.9 | 31.9 | 29.3 | mcfg [fast] | {'1': {'mode': 'off'}, '8': {'mode': 'off'}} |
| Ouro-1.4B-Thinking | 58.7 | 23.0 | 19.9 | mcfg [fast] | {'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}} |
| Ouro-2.6B-Thinking | 115.5 | 45.5 | 40.5 | mcfg [fast] | {'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'use_mid': False, 'use_stage0': False, 'thresholds': 'fast'}} |
| TML-d24-varloop-research | 252.6 | 31.9 | 48.6 | mcfg [conservative] | {'1': {'mode': 'off'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}} |
| huginn-0125 | 116.9 | 99.2 | 53.5 | mcfg [fast] | {'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}} |

The TML native and fixed-depth timing columns use three passes. The gated sweep uses up to five passes. The fixed-depth row of that sweep is 49.1 ms/token at batch one.

![speed](plots/speed.png)

### Inkling-2-Mini: every mode (held-out text, real gated decode loop)

| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |
|---|---|---|---|---|---|
| off | - | 1.0000 | 3.00 | 31.2 | 194.8 |
| mcfg (kv=fill) | conservative | 1.0200 | 2.96 | 33.0 | 204.4 |
| mcfg (kv=fill) | balanced | 1.1073 | 2.92 | 32.3 | 205.7 |
| mcfg (kv=fill) | fast | 1.2311 | 2.86 | 31.6 | 200.4 |
| mcfg (kv=mask) | conservative | 1.0131 | 2.96 | 33.7 | 203.5 |
| mcfg (kv=mask) | balanced | 1.0602 | 2.93 | 162.8 | 225.9 |
| mcfg (kv=mask) | fast | 1.1229 | 2.88 | 212.3 | 244.2 |
| hybrid (kv=fill) | conservative | 1.0239 | 2.97 | 33.6 | 226.6 |
| hybrid (kv=fill) | balanced | 1.3210 | 2.89 | 33.3 | 225.9 |
| hybrid (kv=fill) | fast | 1.4398 | 2.80 | 31.1 | 261.1 |
| stage0 (kv=fill) | conservative | 1.0007 | 3.00 | 32.7 | 257.9 |
| stage0 (kv=fill) | balanced | 1.0136 | 2.98 | 32.8 | 256.0 |
| stage0 (kv=fill) | fast | 1.0136 | 2.98 | 32.7 | 253.7 |
| mcfg (kv=fill) chunk=4 | conservative | 1.0200 | 2.96 | 32.7 | 252.0 |
| mcfg (kv=fill) chunk=4 | balanced | 1.1073 | 2.92 | 32.7 | 253.1 |
| mcfg (kv=fill) chunk=4 | fast | 1.2311 | 2.86 | 29.3 | 256.5 |
| mcfg (kv=fill) | conservative | 1.0195 | 2.96 | 33.6 | 255.1 |
| mcfg (kv=fill) | balanced | 1.1090 | 2.92 | 32.5 | 257.6 |
| mcfg (kv=fill) | fast | 1.2338 | 2.86 | 31.5 | 265.6 |
| mcfg (kv=fill) | conservative | 1.0198 | 2.96 | 32.9 | 248.7 |
| mcfg (kv=fill) | balanced | 1.0932 | 2.93 | 31.7 | 250.5 |
| mcfg (kv=fill) | fast | 1.1932 | 2.86 | 30.9 | 252.7 |
Auto-mode choice: `{'1': {'mode': 'off'}, '8': {'mode': 'off'}}` (tolerance 0.01)

### Ouro-1.4B-Thinking: every mode (held-out text, real gated decode loop)

| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |
|---|---|---|---|---|---|
| off | - | 1.0000 | 4.00 | 22.9 | 141.2 |
| mcfg (kv=fill) | conservative | 0.9985 | 3.91 | 25.2 | 152.3 |
| mcfg (kv=fill) | balanced | 0.9949 | 3.51 | 23.9 | 138.7 |
| mcfg (kv=fill) | fast | 0.9994 | 3.21 | 21.6 | 154.1 |
| mcfg (kv=mask) | conservative | 1.0073 | 3.91 | 25.4 | 154.0 |
| mcfg (kv=mask) | balanced | 1.0845 | 3.51 | 59.5 | 143.2 |
| mcfg (kv=mask) | fast | 1.1391 | 3.23 | 118.7 | 125.1 |
| hybrid (kv=fill) | conservative | 0.9970 | 3.87 | 24.8 | 153.6 |
| hybrid (kv=fill) | balanced | 0.9935 | 3.56 | 23.4 | 141.9 |
| hybrid (kv=fill) | fast | 1.0017 | 3.23 | 22.4 | 132.5 |
| stage0 (kv=fill) | conservative | 0.9993 | 3.91 | 23.5 | 148.0 |
| stage0 (kv=fill) | balanced | 0.9945 | 3.54 | 22.3 | 137.1 |
| stage0 (kv=fill) | fast | 1.0028 | 3.24 | 21.0 | 124.1 |
| mcfg (kv=fill) chunk=4 | conservative | 0.9985 | 3.91 | 23.6 | 148.7 |
| mcfg (kv=fill) chunk=4 | balanced | 0.9949 | 3.51 | 22.7 | 141.0 |
| mcfg (kv=fill) chunk=4 | fast | 0.9994 | 3.21 | 19.9 | 114.5 |
Auto-mode choice: `{'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}}` (tolerance 0.01)

### Ouro-2.6B-Thinking: every mode (held-out text, real gated decode loop)

| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |
|---|---|---|---|---|---|
| off | - | 1.0000 | 4.00 | 43.7 | 283.6 |
| mcfg (kv=fill) | conservative | 1.0059 | 3.86 | 46.5 | 294.0 |
| mcfg (kv=fill) | balanced | 1.0025 | 3.48 | 44.5 | 273.0 |
| mcfg (kv=fill) | fast | 1.0014 | 3.12 | 42.3 | 255.4 |
| mcfg (kv=mask) | conservative | 1.0539 | 3.86 | 231.1 | 294.0 |
| mcfg (kv=mask) | balanced | 1.1269 | 3.51 | 224.2 | 271.7 |
| mcfg (kv=mask) | fast | 1.1702 | 3.20 | 237.3 | 253.1 |
| hybrid (kv=fill) | conservative | 1.0028 | 3.65 | 45.6 | 280.0 |
| hybrid (kv=fill) | balanced | 1.0095 | 3.38 | 42.0 | 256.4 |
| hybrid (kv=fill) | fast | 1.0454 | 3.13 | 41.5 | 250.9 |
| stage0 (kv=fill) | conservative | 1.0053 | 3.86 | 44.7 | 289.0 |
| stage0 (kv=fill) | balanced | 1.0053 | 3.51 | 42.8 | 275.8 |
| stage0 (kv=fill) | fast | 1.0100 | 3.29 | 41.5 | 278.2 |
| mcfg (kv=fill) chunk=4 | conservative | 1.0059 | 3.86 | 45.9 | 347.5 |
| mcfg (kv=fill) chunk=4 | balanced | 1.0025 | 3.48 | 45.8 | 344.6 |
| mcfg (kv=fill) chunk=4 | fast | 1.0014 | 3.12 | 40.5 | 235.5 |
| mcfg (kv=fill) | conservative | 1.0083 | 3.87 | 45.8 | 267.1 |
| mcfg (kv=fill) | balanced | 1.0042 | 3.52 | 43.6 | 246.3 |
| mcfg (kv=fill) | fast | 1.0070 | 3.27 | 41.9 | 241.6 |
| mcfg (kv=fill) | conservative | 0.9987 | 4.00 | 46.0 | 303.4 |
| mcfg (kv=fill) | balanced | 0.9979 | 3.97 | 45.8 | 241.9 |
| mcfg (kv=fill) | fast | 1.0015 | 3.78 | 44.3 | 230.5 |
Auto-mode choice: `{'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'use_mid': False, 'use_stage0': False, 'thresholds': 'fast'}}` (tolerance 0.01)

### TML-d24-varloop-research: every mode (held-out text, real gated decode loop)

| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |
|---|---|---|---|---|---|
| off | - | 1.0000 | 5.00 | 49.1 | 352.8 |
| mcfg (kv=fill) | conservative | 0.9954 | 4.61 | 50.3 | 376.4 |
| mcfg (kv=fill) | balanced | 0.9958 | 4.53 | 51.1 | 377.5 |
| mcfg (kv=fill) | fast | 0.9958 | 4.53 | 51.4 | 380.5 |
| mcfg (kv=mask) | conservative | 0.9914 | 4.66 | 273.1 | 414.3 |
| mcfg (kv=mask) | balanced | 0.9889 | 4.64 | 275.3 | 409.3 |
| mcfg (kv=mask) | fast | 0.9889 | 4.64 | 272.9 | 404.2 |
| hybrid (kv=fill) | conservative | 0.9918 | 4.32 | 51.6 | 376.1 |
| hybrid (kv=fill) | balanced | 0.9907 | 4.25 | 51.4 | 382.1 |
| hybrid (kv=fill) | fast | 0.9907 | 4.25 | 51.6 | 381.9 |
| stage0 (kv=fill) | conservative | 0.9947 | 4.76 | 51.5 | 368.9 |
| stage0 (kv=fill) | balanced | 0.9947 | 4.76 | 51.0 | 366.0 |
| stage0 (kv=fill) | fast | 0.9947 | 4.76 | 50.2 | 360.6 |
| mcfg (kv=fill) chunk=4 | conservative | 0.9954 | 4.61 | 48.6 | 354.9 |
| mcfg (kv=fill) chunk=4 | balanced | 0.9958 | 4.53 | 49.0 | 355.9 |
| mcfg (kv=fill) chunk=4 | fast | 0.9958 | 4.53 | 48.8 | 340.8 |
Auto-mode choice: `{'1': {'mode': 'off'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}}` (tolerance 0.01)

### huginn-0125: every mode (held-out text, real gated decode loop)

| mode | thresholds | perplexity × full depth | avg passes | ms/token b1 | ms/token b8 |
|---|---|---|---|---|---|
| off | - | 1.0000 | 32.00 | 98.1 | 163.0 |
| mcfg (kv=fill) | conservative | 1.0098 | 23.57 | 73.9 | 136.5 |
| mcfg (kv=fill) | balanced | 1.0145 | 18.22 | 61.3 | 112.7 |
| mcfg (kv=fill) | fast | 1.0037 | 16.71 | 56.2 | 97.6 |
| mcfg (kv=mask) | conservative | 1.4796 | 29.76 | 170.7 | 180.9 |
| mcfg (kv=mask) | balanced | 1.7785 | 27.41 | 150.0 | 158.6 |
| mcfg (kv=mask) | fast | 2.0466 | 26.29 | 144.9 | 150.9 |
| hybrid (kv=fill) | conservative | 1.0146 | 22.16 | 73.2 | 137.7 |
| hybrid (kv=fill) | balanced | 1.0145 | 17.42 | 62.0 | 115.9 |
| hybrid (kv=fill) | fast | 1.0080 | 15.63 | 56.0 | 101.9 |
| stage0 (kv=fill) | conservative | 1.0003 | 28.95 | 85.1 | 150.3 |
| stage0 (kv=fill) | balanced | 1.0111 | 23.09 | 70.0 | 116.4 |
| stage0 (kv=fill) | fast | 1.0204 | 19.09 | 60.4 | 101.3 |
| mcfg (kv=fill) chunk=4 | conservative | 1.0098 | 23.57 | 66.2 | 110.3 |
| mcfg (kv=fill) chunk=4 | balanced | 1.0145 | 18.22 | 59.6 | 93.7 |
| mcfg (kv=fill) chunk=4 | fast | 1.0037 | 16.71 | 53.5 | 93.8 |
| mcfg (kv=fill) | conservative | 1.0044 | 28.57 | 88.0 | 163.5 |
| mcfg (kv=fill) | balanced | 1.0140 | 21.78 | 69.1 | 120.7 |
| mcfg (kv=fill) | fast | 1.0154 | 17.54 | 59.0 | 102.1 |
| mcfg (kv=fill) | conservative | 1.0011 | 30.08 | 94.2 | 169.3 |
| mcfg (kv=fill) | balanced | 1.0076 | 24.22 | 73.3 | 132.2 |
| mcfg (kv=fill) | fast | 1.0228 | 19.51 | 64.1 | 115.3 |
Auto-mode choice: `{'1': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}, '8': {'mode': 'mcfg', 'kv_policy': 'fill', 'chunk': 4, 'thresholds': 'fast'}}` (tolerance 0.01)

## Which signal predicts that another pass helps? (AUROC on calibration tokens)

- **Inkling-2-Mini**: b_entropy 0.960, b_unconf 0.954, b_kl_prev 0.931, b_entropy_diff 0.818, hybrid 0.705, ternary 0.692, b_argmax_changed 0.630, b_cosine 0.560, s0_msg 0.551, delta 0.509, router 0.486, state 0.430
- **Ouro-1.4B-Thinking**: s0_ouro_exit 0.880, union 0.804, hybrid 0.798, ternary 0.797, state 0.796, delta 0.754
- **Ouro-2.6B-Thinking**: s0_ouro_exit 0.865, hybrid 0.787, union 0.782, state 0.778, ternary 0.775, delta 0.761
- **TML-d24-varloop-research**: b_kl_prev 0.865, b_unconf 0.837, b_entropy 0.805, b_entropy_diff 0.737, hybrid 0.655, b_argmax_changed 0.631, ternary 0.605, b_cosine 0.583, state 0.575, s0_msg 0.571, router 0.514, delta 0.507
- **huginn-0125**: hybrid 0.905, state 0.900, ternary 0.900, delta 0.898, union 0.898

![auroc](plots/auroc.png)  (blue = MCFG signals, orange = baselines / model's own signals)

## Checkpoint 2: MCFG vs baselines at matched false-stop rate (out-of-sample)

Thresholds fit on the calibration pool; numbers measured on WikiText-103 test + GSM8K test + HumanEval.

### huginn-0125

| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |
|---|---|---|---|
| **mcfg (exact)** | 0.565 | 0.040 |  |
| **hybrid (exact)** | 0.573 | 0.037 |  |
| state | 0.579 | 0.040 | 0.900 |
| b_cosine | 0.579 | 0.040 | 0.900 |
| **hybrid (uniform)** | 0.587 | 0.038 |  |
| **hybrid (importance)** | 0.587 | 0.034 |  |
| **mcfg (uniform)** | 0.592 | 0.038 |  |
| **mcfg (importance)** | 0.599 | 0.036 |  |
| b_kl_prev | 0.611 | 0.043 | 0.950 |
| b_entropy_diff | 0.760 | 0.041 | 0.868 |
| b_unconf | 0.947 | 0.045 | 0.718 |
| b_entropy | 0.948 | 0.052 | 0.714 |
| b_argmax_changed | 1.313 | 0.000 | 0.598 |

### Inkling-2-Mini

| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |
|---|---|---|---|
| **hybrid (uniform)** | 0.975 | 0.033 |  |
| **hybrid (importance)** | 0.975 | 0.033 |  |
| **hybrid (exact)** | 0.975 | 0.033 |  |
| **mcfg (importance)** | 0.980 | 0.033 |  |
| **mcfg (uniform)** | 0.980 | 0.033 |  |
| **mcfg (exact)** | 0.981 | 0.032 |  |
| s0_msg | 0.988 | 0.026 | 0.588 |
| state | 0.988 | 0.030 | 0.453 |
| b_cosine | 0.988 | 0.024 | 0.612 |
| b_entropy | 1.257 | 0.050 | 0.955 |
| b_unconf | 1.259 | 0.045 | 0.947 |
| b_kl_prev | 1.262 | 0.045 | 0.923 |
| b_entropy_diff | 1.276 | 0.043 | 0.817 |
| b_argmax_changed | 1.304 | 0.000 | 0.621 |

### Ouro-1.4B-Thinking

| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |
|---|---|---|---|
| b_kl_prev | 0.809 | 0.047 | 0.902 |
| b_entropy | 0.842 | 0.039 | 0.850 |
| s0_ouro_exit | 0.850 | 0.057 | 0.859 |
| **mcfg (uniform)** | 0.851 | 0.055 |  |
| b_unconf | 0.851 | 0.033 | 0.845 |
| **hybrid (exact)** | 0.852 | 0.062 |  |
| **hybrid (uniform)** | 0.853 | 0.059 |  |
| **hybrid (importance)** | 0.859 | 0.060 |  |
| **mcfg (exact)** | 0.862 | 0.066 |  |
| b_entropy_diff | 0.867 | 0.052 | 0.853 |
| b_cosine | 0.868 | 0.050 | 0.783 |
| state | 0.870 | 0.050 | 0.784 |
| **mcfg (importance)** | 0.870 | 0.060 |  |
| b_argmax_changed | 1.039 | 0.000 | 0.682 |

### Ouro-2.6B-Thinking

| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |
|---|---|---|---|
| b_kl_prev | 0.742 | 0.050 | 0.906 |
| b_entropy | 0.789 | 0.048 | 0.844 |
| b_unconf | 0.793 | 0.048 | 0.840 |
| b_entropy_diff | 0.815 | 0.048 | 0.854 |
| s0_ouro_exit | 0.815 | 0.048 | 0.862 |
| **mcfg (exact)** | 0.826 | 0.054 |  |
| **hybrid (importance)** | 0.830 | 0.049 |  |
| **mcfg (uniform)** | 0.833 | 0.053 |  |
| **mcfg (importance)** | 0.833 | 0.058 |  |
| **hybrid (exact)** | 0.840 | 0.044 |  |
| **hybrid (uniform)** | 0.842 | 0.045 |  |
| b_cosine | 0.858 | 0.039 | 0.783 |
| state | 0.860 | 0.039 | 0.776 |
| b_argmax_changed | 1.020 | 0.000 | 0.660 |

### TML-d24-varloop-research

| method | compute vs full depth | false-stop rate (benchmark) | AUROC (benchmark) |
|---|---|---|---|
| b_cosine | 0.810 | 0.033 | 0.585 |
| state | 0.811 | 0.035 | 0.583 |
| s0_msg | 0.823 | 0.035 | 0.559 |
| **hybrid (importance)** | 0.841 | 0.026 |  |
| **hybrid (uniform)** | 0.866 | 0.025 |  |
| **mcfg (uniform)** | 0.875 | 0.026 |  |
| **hybrid (exact)** | 0.877 | 0.024 |  |
| **mcfg (importance)** | 0.883 | 0.023 |  |
| **mcfg (exact)** | 0.886 | 0.022 |  |
| b_kl_prev | 0.917 | 0.032 | 0.844 |
| b_unconf | 0.929 | 0.028 | 0.820 |
| b_entropy | 0.949 | 0.030 | 0.773 |
| b_entropy_diff | 1.007 | 0.030 | 0.719 |
| b_argmax_changed | 1.365 | 0.000 | 0.632 |

![checkpoint2](plots/checkpoint2.png)

## Checkpoint 1: KV carry-forward under random halting (perplexity × all-passes baseline)

### huginn-0125 (16 passes)

| setting | wikitext_test | gsm8k_test | humaneval |
|---|---|---|---|
| all tokens 16 passes (q=0) | 1.000 | 1.000 | 1.000 |
| halt after 4 pass(es) w.p. 0.25, fill | 1.244 | 1.186 | 1.152 |
| halt after 4 pass(es) w.p. 0.25, mask | 1.708 | 2.016 | 1.465 |
| halt after 4 pass(es) w.p. 0.5, fill | 1.385 | 1.362 | 1.274 |
| halt after 4 pass(es) w.p. 0.5, mask | 2.042 | 2.612 | 2.049 |
| halt after 4 pass(es) w.p. 1.0, fill | 2.065 | 1.696 | 1.538 |
| halt after 4 pass(es) w.p. 1.0, mask | 2.065 | 1.696 | 1.538 |
| halt after 8 pass(es) w.p. 0.25, fill | 1.093 | 1.039 | 1.030 |
| halt after 8 pass(es) w.p. 0.25, mask | 1.511 | 1.775 | 1.277 |
| halt after 8 pass(es) w.p. 0.5, fill | 1.119 | 1.068 | 1.044 |
| halt after 8 pass(es) w.p. 0.5, mask | 1.687 | 2.162 | 1.633 |
| halt after 8 pass(es) w.p. 1.0, fill | 1.197 | 1.110 | 1.070 |
| halt after 8 pass(es) w.p. 1.0, mask | 1.197 | 1.110 | 1.070 |

### TML-d24-varloop-research (3 passes)

| setting | wikitext_test | gsm8k_test | humaneval |
|---|---|---|---|
| all tokens 3 passes (q=0) | 1.000 | 1.000 | 1.000 |
| halt after 1 pass(es) w.p. 0.25, fill | 0.999 | 1.029 | 1.017 |
| halt after 1 pass(es) w.p. 0.25, mask | 1.096 | 1.048 | 1.093 |
| halt after 1 pass(es) w.p. 0.5, fill | 1.012 | 1.029 | 1.019 |
| halt after 1 pass(es) w.p. 0.5, mask | 1.119 | 1.058 | 1.070 |
| halt after 1 pass(es) w.p. 1.0, fill | 1.035 | 1.050 | 1.028 |
| halt after 1 pass(es) w.p. 1.0, mask | 1.032 | 1.051 | 1.030 |
| halt after 2 pass(es) w.p. 0.25, fill | 0.997 | 1.004 | 1.007 |
| halt after 2 pass(es) w.p. 0.25, mask | 1.027 | 1.014 | 1.033 |
| halt after 2 pass(es) w.p. 0.5, fill | 1.000 | 1.003 | 1.007 |
| halt after 2 pass(es) w.p. 0.5, mask | 1.030 | 1.001 | 1.031 |
| halt after 2 pass(es) w.p. 1.0, fill | 1.010 | 1.010 | 1.012 |
| halt after 2 pass(es) w.p. 1.0, mask | 1.009 | 1.009 | 1.013 |

## Phase 2: `mcfg serve` on real models

- **huginn-0125**: OK - completion, chat, streaming; mode mcfg, 12.956521987915039 passes/token
- **Inkling-2-Mini**: OK - completion, chat, streaming; mode off, 3.0 passes/token
- **Ouro-1.4B-Thinking**: OK - completion, chat, streaming; mode mcfg, 3.0 passes/token
- **TML-d24-varloop-research**: OK - completion, chat, streaming; mode off, 5.0 passes/token

## Phase 3: quantized formats (perplexity × bf16, full depth)

| model | format | size GB | ppl × bf16 | equivalence |
|---|---|---|---|---|
| Ouro-1.4B-Thinking | bf16 | — | 1.0000 | ok |
| Ouro-1.4B-Thinking | gptq_int4 | 1.05 | 1.0857 | ok |
| Ouro-1.4B-Thinking | gguf_q8_0 | 1.62 | 1.0007 | ok |
| Ouro-1.4B-Thinking | gguf_q4_0 | 0.95 | 1.0292 | ok |
| huginn-0125 | bf16 | — | 1.0000 | ok |
| huginn-0125 | gptq_int4 | 3.07 | 1.0299 | ok |
| huginn-0125 | gguf_q8_0 | 4.48 | 1.0002 | ok |
| huginn-0125 | gguf_q4_0 | 2.70 | 1.0216 | ok |

## Tests

186 passed, 0 failed, 0 skipped

- toy + unit: 176 passed in 73.18s (0:01:13)
- Huginn + Ouro (real): 6 passed in 47.72s
- TML (real): 4 passed in 70.83s (0:01:10)

### Inkling graph and eager follow-up

The original benchmark and calibration tables above predate the graph fix. The first Inkling test run passed three of four tests. The five-pass graph-versus-eager case failed. The fix aligned the attention key widths and the expert implementation across both decode paths. The failed test passed on rerun. Across three prompts at three and five passes, generated tokens matched and the maximum teacher-forced logit difference between graph and eager was zero in all six cases. [Before](inkling_graph_diag.json) · [After](inkling_graph_diag_fixed.json)

A fresh batch-one, three-pass benchmark of the released wrapper measured native Inkling at 204.4 ms/token and MCFG at fixed depth at 32.3 ms/token (6.33× the native decode rate). The run used a single prompt and 24 decode steps on the RTX PRO 6000 with the reference PyTorch causal convolution. Native timing subtracts a one-token generation from a 25-token generation. MCFG timing takes the faster of two decode telemetry measurements. Auto mode selected full depth during calibration. [Post-fix timing](bench_inkling_fixed.json)
