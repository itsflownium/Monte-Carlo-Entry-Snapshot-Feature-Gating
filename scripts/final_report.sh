#!/usr/bin/env bash
# After every queue finishes: build results/REPORT.md + plots.
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH
until [ -f logs/queue.done ] && [ -f logs/phase3.done ]; do sleep 30; done
( . envs/core/bin/activate; python evals/plot_results.py > logs/report.log 2>&1 )
echo "$(date +%H:%M:%S) report written: results/REPORT.md" >> logs/queue.log
touch logs/all.done
