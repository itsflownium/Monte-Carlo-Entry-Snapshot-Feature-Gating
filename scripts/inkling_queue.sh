#!/usr/bin/env bash
# Inkling 2 Mini through the wrapper. Its auto-mode / benchmark timing must run alone on the GPU,
# so this starts after every other queue (and the first report) has finished.
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH; mkdir -p results logs
until [ -f logs/all.done ]; do sleep 30; done
M=thinkingmachines/Inkling-2-Mini
step() { echo "$(date +%H:%M:%S) $*" >> logs/queue.log; }
step "Inkling 2 Mini: tests"
( . envs/core/bin/activate
  MCFG_TML_MODEL=$M python -m pytest -q tests/test_real_tml.py > logs/ink_tests.log 2>&1
  step "Inkling 2 Mini: calibration + auto mode"
  python scripts/calibrate_model.py $M --n 48 --len 384 > logs/cal_inkling.log 2>&1
  step "Inkling 2 Mini: benchmark"
  python benchmarks/bench_overhead.py $M --passes 3 --tokens 24 --out results/bench_inkling.json > /dev/null 2>&1
  step "Inkling 2 Mini: serve check"
  python scripts/serve_smoke.py $M 8014 results/serve_inkling.json > logs/serve_inkling.log 2>&1
  step "Inkling 2 Mini: pilot (checkpoint 2)"
  python evals/run_pilot.py $M --n 48 --out results/pilot_inkling.json > logs/pilot_inkling.log 2>&1
  python evals/plot_results.py > logs/report.log 2>&1 )
step "Inkling 2 Mini done; report rebuilt"
touch logs/inkling.done
