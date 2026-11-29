#!/usr/bin/env bash
# Resume the full run after the (preemptible) GPU machine restarts: every step is skipped if its output
# already exists, so only interrupted / not-yet-run work is redone. Timing-sensitive steps run alone.
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH; mkdir -p results logs exports
# single instance: if another copy (e.g. started by a second agent) already holds the lock, exit
exec 9>logs/resume.lock
flock -n 9 || { echo "$(date +%H:%M:%S) resume_queue already running; not starting a second copy" >> logs/queue.log; exit 0; }
C=src/ash/calibrations
step() { echo "$(date +%H:%M:%S) $*" >> logs/queue.log; }
done_log() { [ -f "$1" ] && grep -q "$2" "$1"; }
has() { [ -f "$1" ]; }
legacy() { ( . envs/legacy/bin/activate; "$@" ); }
core() { ( . envs/core/bin/activate; "$@" ); }
step "resume after restart"

# ---- Phase 1: auto-mode re-runs (timing: alone)
done_log logs/am_ouro14.log "auto mode choice" || legacy python scripts/rerun_automode.py ByteDance/Ouro-1.4B-Thinking $C/Ouro-1.4B-Thinking.json > logs/am_ouro14.log 2>&1
done_log logs/am_huginn.log "auto mode choice" || legacy python scripts/rerun_automode.py tomg-group-umd/huginn-0125 $C/huginn-0125.json --hold-n 4 --hold-len 96 > logs/am_huginn.log 2>&1
done_log logs/am_ouro26.log "auto mode choice" || legacy python scripts/rerun_automode.py ByteDance/Ouro-2.6B-Thinking $C/Ouro-2.6B-Thinking.json > logs/am_ouro26.log 2>&1
# ---- Phase 1: benchmarks (timing: alone)
bench() {  # env model passes tokens out only
  f=$5; key=$([ "$6" = hf ] && echo hf_ms_per_token || echo "ash_off_ms_per_token|mcfg_off_ms_per_token")
  if ! ( [ -f "$f" ] && grep -qE "$key" "$f" ); then
    ( . envs/$1/bin/activate; python benchmarks/bench_overhead.py $2 --passes $3 --tokens $4 --only $6 --out $f > /dev/null 2>&1 )
  fi
}
step "benchmarks"
bench hf457 ByteDance/Ouro-1.4B-Thinking 4 48 results/bench_ouro14.json hf
bench hf457 ByteDance/Ouro-2.6B-Thinking 4 48 results/bench_ouro26.json hf
bench hf453 tomg-group-umd/huginn-0125 32 24 results/bench_huginn.json hf
bench legacy ByteDance/Ouro-1.4B-Thinking 4 48 results/bench_ouro14.json ours
bench legacy ByteDance/Ouro-2.6B-Thinking 4 48 results/bench_ouro26.json ours
bench legacy tomg-group-umd/huginn-0125 32 24 results/bench_huginn.json ours
bench core thinkingmachines/TML-d24-varloop-research 3 24 results/bench_tml.json hf
bench core thinkingmachines/TML-d24-varloop-research 3 24 results/bench_tml.json ours
touch logs/phase1_timing.done
# ---- tests
has results/tests.json || { step "tests"; scripts/run_tests.sh > logs/tests.log 2>&1; }
# ---- Phase 2: serve checks
step "phase 2: serve checks"
has results/serve_ouro14.json || legacy python scripts/serve_smoke.py ByteDance/Ouro-1.4B-Thinking 8011 results/serve_ouro14.json >> logs/serve_smoke.log 2>&1
has results/serve_huginn.json || legacy python scripts/serve_smoke.py tomg-group-umd/huginn-0125 8012 results/serve_huginn.json >> logs/serve_smoke.log 2>&1
has results/serve_tml.json || core python scripts/serve_smoke.py thinkingmachines/TML-d24-varloop-research 8013 results/serve_tml.json >> logs/serve_smoke.log 2>&1
touch logs/phase12.done
# ---- Phase 3 (in parallel with Phase 4; neither is timing-sensitive)
(
  has results/quant_Ouro-1.4B-Thinking.json || legacy python scripts/phase3_check.py ByteDance/Ouro-1.4B-Thinking > logs/p3_ouro14.log 2>&1
  has results/quant_huginn-0125.json || legacy python scripts/phase3_check.py tomg-group-umd/huginn-0125 > logs/p3_huginn.log 2>&1
  touch logs/phase3.done
) &
# ---- Phase 4
step "phase 4"
has results/pilot_ouro14.json || legacy python evals/run_pilot.py ByteDance/Ouro-1.4B-Thinking --out results/pilot_ouro14.json > logs/pilot_ouro14.log 2>&1
has results/pilot_huginn.json || legacy python evals/run_pilot.py tomg-group-umd/huginn-0125 --n 30 --len 256 --out results/pilot_huginn.json > logs/pilot_huginn.log 2>&1
has results/pilot_ouro26.json || legacy python evals/run_pilot.py ByteDance/Ouro-2.6B-Thinking --out results/pilot_ouro26.json > logs/pilot_ouro26.log 2>&1
has results/pilot_tml.json || core python evals/run_pilot.py thinkingmachines/TML-d24-varloop-research --n 48 --out results/pilot_tml.json > logs/pilot_tml.log 2>&1
has results/kv_sanity_tml.json || core python evals/run_kv_sanity.py thinkingmachines/TML-d24-varloop-research --passes 3 --out results/kv_sanity_tml.json > logs/kv_tml.log 2>&1
has results/kv_sanity_huginn.json || legacy python evals/run_kv_sanity.py tomg-group-umd/huginn-0125 --passes 16 --halt-after 4,8 --per-source 4 --len 160 --out results/kv_sanity_huginn.json > logs/kv_huginn.log 2>&1
touch logs/queue.done
wait
core python evals/plot_results.py > logs/report.log 2>&1
step "report written"; touch logs/all.done
# ---- Inkling 2 Mini (timing: alone, after everything else)
M=thinkingmachines/Inkling-2-Mini
step "Inkling 2 Mini"
done_log logs/ink_tests.log "passed" || ( . envs/core/bin/activate; ASH_TML_MODEL=$M python -m pytest -q tests/test_real_tml.py > logs/ink_tests.log 2>&1 )
has $C/Inkling-2-Mini.json || core python scripts/calibrate_model.py $M --n 48 --len 384 > logs/cal_inkling.log 2>&1
bench core $M 3 24 results/bench_inkling.json hf
bench core $M 3 24 results/bench_inkling.json ours
has results/serve_inkling.json || core python scripts/serve_smoke.py $M 8014 results/serve_inkling.json > logs/serve_inkling.log 2>&1
has results/pilot_inkling.json || core python evals/run_pilot.py $M --n 48 --out results/pilot_inkling.json > logs/pilot_inkling.log 2>&1
core python evals/plot_results.py > logs/report.log 2>&1
step "all done (incl. Inkling 2 Mini)"; touch logs/inkling.done
