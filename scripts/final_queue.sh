#!/bin/bash
# Final GPU queue: Inkling auto-mode rerun, Ouro-2.6B re-timing, task-accuracy evals on all five models.
# Resume completed steps. Use the core lane's lock before retrying its models.
set -e
cd ~/ash || exit 1
mkdir -p results logs
exec 9>logs/final.lock; flock -n 9 || { echo "final queue already running"; exit 0; }
step() { echo "$(date -u +%H:%M:%S) $*" | tee -a logs/final_queue.log; }
legacy() { ( . envs/legacy/bin/activate; "$@" ); }
core() { ( . envs/core/bin/activate; "$@" ); }
has() { [ -s "$1" ]; }
complete() { [ -s "$1" ] && python3 -c 'import json, sys; sys.exit("identical_outputs" not in json.load(open(sys.argv[1])))' "$1"; }

accuracy() {
  local env=$1 model=$2 log=$3
  local out="results/accuracy_${model##*/}.json"
  if complete "$out"; then return 0; fi
  step "accuracy ${model##*/}"
  "$env" python evals/run_accuracy.py "$model" > "$log" 2>&1
  complete "$out"
}

step "start"
# 1. Inkling 2 Mini auto-mode sweep on the aligned eager/graph code (rewrites its bundled calibration)
if [ ! -f logs/rerun_inkling.done ]; then
  step "Inkling auto-mode rerun"
  core python scripts/rerun_automode.py thinkingmachines/Inkling-2-Mini src/ash/calibrations/Inkling-2-Mini.json \
    > logs/rerun_inkling.log 2>&1
  touch logs/rerun_inkling.done
fi
# 2. Ouro-2.6B (and Ouro-1.4B for comparison): interleaved re-timing of full depth vs deployed setting
has results/retime_Ouro-2.6B-Thinking.json || { step "retime Ouro-2.6B"; legacy python scripts/retime_choice.py ByteDance/Ouro-2.6B-Thinking > logs/retime_ouro26.log 2>&1; }
has results/retime_Ouro-1.4B-Thinking.json || { step "retime Ouro-1.4B"; legacy python scripts/retime_choice.py ByteDance/Ouro-1.4B-Thinking > logs/retime_ouro14.log 2>&1; }
# 3. Task accuracy, full depth vs gated (batch 8)
accuracy legacy ByteDance/Ouro-1.4B-Thinking logs/acc_ouro14.log
accuracy legacy tomg-group-umd/huginn-0125 logs/acc_huginn.log
accuracy legacy ByteDance/Ouro-2.6B-Thinking logs/acc_ouro26.log
exec 8>>logs/final_core.lock
flock 8
accuracy core thinkingmachines/TML-d24-varloop-research logs/acc_tml.log
accuracy core thinkingmachines/Inkling-2-Mini logs/acc_inkling.log
step "all done"; touch logs/final.done
