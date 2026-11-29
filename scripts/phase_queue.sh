#!/usr/bin/env bash
# Phase 1 finish (timing-sensitive steps run alone) -> Phase 2 real-model serve check -> Phase 4 experiments.
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH; mkdir -p results logs
C=src/mcfg/calibrations
step() { echo "$(date +%H:%M:%S) $*" >> logs/queue.log; }
step "TML calibration"
( . envs/core/bin/activate; python scripts/calibrate_model.py thinkingmachines/TML-d24-varloop-research --n 48 --len 384 > logs/cal_tml.log 2>&1 )
step "automode re-runs"
( . envs/legacy/bin/activate
  python scripts/rerun_automode.py ByteDance/Ouro-1.4B-Thinking $C/Ouro-1.4B-Thinking.json > logs/am_ouro14.log 2>&1
  python scripts/rerun_automode.py tomg-group-umd/huginn-0125 $C/huginn-0125.json --hold-n 4 --hold-len 96 > logs/am_huginn.log 2>&1
  python scripts/rerun_automode.py ByteDance/Ouro-2.6B-Thinking $C/Ouro-2.6B-Thinking.json > logs/am_ouro26.log 2>&1 )
step "benchmarks"
( . envs/hf457/bin/activate
  python benchmarks/bench_overhead.py ByteDance/Ouro-1.4B-Thinking --passes 4 --only hf --out results/bench_ouro14.json > /dev/null 2>&1
  python benchmarks/bench_overhead.py ByteDance/Ouro-2.6B-Thinking --passes 4 --only hf --out results/bench_ouro26.json > /dev/null 2>&1 )
( . envs/hf453/bin/activate
  python benchmarks/bench_overhead.py tomg-group-umd/huginn-0125 --passes 32 --tokens 24 --only hf --out results/bench_huginn.json > /dev/null 2>&1 )
( . envs/legacy/bin/activate
  python benchmarks/bench_overhead.py ByteDance/Ouro-1.4B-Thinking --passes 4 --only ours --out results/bench_ouro14.json > /dev/null 2>&1
  python benchmarks/bench_overhead.py ByteDance/Ouro-2.6B-Thinking --passes 4 --only ours --out results/bench_ouro26.json > /dev/null 2>&1
  python benchmarks/bench_overhead.py tomg-group-umd/huginn-0125 --passes 32 --tokens 24 --only ours --out results/bench_huginn.json > /dev/null 2>&1 )
( . envs/core/bin/activate
  python benchmarks/bench_overhead.py thinkingmachines/TML-d24-varloop-research --passes 3 --tokens 24 --out results/bench_tml.json > /dev/null 2>&1 )
touch logs/phase1_timing.done
step "tests"
scripts/run_tests.sh > logs/tests.log 2>&1
step "phase 2: serve smoke (Ouro-1.4B, Huginn)"
( . envs/legacy/bin/activate
  python scripts/serve_smoke.py ByteDance/Ouro-1.4B-Thinking 8011 results/serve_ouro14.json > logs/serve_smoke.log 2>&1
  python scripts/serve_smoke.py tomg-group-umd/huginn-0125 8012 results/serve_huginn.json >> logs/serve_smoke.log 2>&1 )
( . envs/core/bin/activate
  python scripts/serve_smoke.py thinkingmachines/TML-d24-varloop-research 8013 results/serve_tml.json >> logs/serve_smoke.log 2>&1 )
touch logs/phase12.done
step "phase 4: pilots"
( . envs/legacy/bin/activate
  python evals/run_pilot.py ByteDance/Ouro-1.4B-Thinking --out results/pilot_ouro14.json > logs/pilot_ouro14.log 2>&1
  python evals/run_pilot.py tomg-group-umd/huginn-0125 --n 30 --len 256 --out results/pilot_huginn.json > logs/pilot_huginn.log 2>&1
  python evals/run_pilot.py ByteDance/Ouro-2.6B-Thinking --out results/pilot_ouro26.json > logs/pilot_ouro26.log 2>&1 )
( . envs/core/bin/activate
  python evals/run_pilot.py thinkingmachines/TML-d24-varloop-research --n 48 --out results/pilot_tml.json > logs/pilot_tml.log 2>&1
  step "phase 4: kv sanity"
  python evals/run_kv_sanity.py thinkingmachines/TML-d24-varloop-research --passes 3 --out results/kv_sanity_tml.json > logs/kv_tml.log 2>&1 )
( . envs/legacy/bin/activate
  python evals/run_kv_sanity.py tomg-group-umd/huginn-0125 --passes 16 --halt-after 4,8 --per-source 4 --len 160 --out results/kv_sanity_huginn.json > logs/kv_huginn.log 2>&1 )
step "queue done"
touch logs/queue.done
