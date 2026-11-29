#!/usr/bin/env bash
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH; mkdir -p results logs exports
until [ -f logs/phase12.done ]; do sleep 20; done
echo "$(date +%H:%M:%S) phase 3 checks" >> logs/queue.log
( . envs/legacy/bin/activate
  python scripts/phase3_check.py ByteDance/Ouro-1.4B-Thinking > logs/p3_ouro14.log 2>&1
  python scripts/phase3_check.py tomg-group-umd/huginn-0125 > logs/p3_huginn.log 2>&1 )
echo "$(date +%H:%M:%S) phase 3 done" >> logs/queue.log
touch logs/phase3.done
