#!/bin/bash
# Second lane for the final queue: runs the core-env accuracy evals (Inkling 2 Mini, TML) alongside
# scripts/final_queue.sh so the two halves overlap on the GPU. The main lane waits for this lock
# before retrying unfinished core results. Note: ms/token in accuracy files from overlapping runs is
# not a clean latency number; latency comes from the bench/retime results.
cd ~/ash || exit 1
mkdir -p results logs
exec 8>logs/final_core.lock; flock -n 8 || { echo "core lane already running"; exit 0; }
step() { echo "$(date -u +%H:%M:%S) [core lane] $*" | tee -a logs/final_queue.log; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {  # run <result json> <log> <model>
  local out=$1 logf=$2 model=$3
  if complete "$out"; then return 0; fi
  step "accuracy $model"
  if ( . envs/core/bin/activate; python evals/run_accuracy.py "$model" --out "$out" ) > "$logf" 2>&1 \
     && complete "$out"; then
    step "done $model"
  else
    if ! complete "$out"; then rm -f "$out"; fi
    step "FAILED $model (see $logf)"
  fi
}
complete() { [ -s "$1" ] && python3 -c 'import json, sys; sys.exit("identical_outputs" not in json.load(open(sys.argv[1])))' "$1"; }
run results/accuracy_Inkling-2-Mini.json logs/acc_inkling_core.log thinkingmachines/Inkling-2-Mini
run results/accuracy_TML-d24-varloop-research.json logs/acc_tml_core.log thinkingmachines/TML-d24-varloop-research
step "finished"; touch logs/final_core.done
