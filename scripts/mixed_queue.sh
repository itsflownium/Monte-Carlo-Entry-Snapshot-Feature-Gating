#!/bin/bash
# Batch-8 repeated-prompt vs mixed-prompt timing for every gated model. Resumable; single instance.
cd ~/ash || exit 1
mkdir -p results logs
exec 9>logs/mixed.lock; flock -n 9 || { echo "already running"; exit 0; }
step() { echo "$(date -u +%H:%M:%S) $*" | tee -a logs/mixed_queue.log; }
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /-/g')
run() {  # env model short
  if ls results/retime_mixed_$3_$G.json >/dev/null 2>&1 && grep -q '"b8_mixed"' results/retime_mixed_$3_$G.json; then return; fi
  step "$3"; ( . envs/$1/bin/activate; python scripts/retime_mixed.py $2 ) > logs/mixed_$3.log 2>&1 || step "FAILED $3"
}
run legacy ByteDance/Ouro-1.4B-Thinking Ouro-1.4B-Thinking
run legacy tomg-group-umd/huginn-0125 huginn-0125
run legacy ByteDance/Ouro-2.6B-Thinking Ouro-2.6B-Thinking
run core thinkingmachines/TML-d24-varloop-research TML-d24-varloop-research
step "done"; touch logs/mixed.done
