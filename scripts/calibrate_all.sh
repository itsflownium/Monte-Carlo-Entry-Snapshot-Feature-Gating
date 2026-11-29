#!/usr/bin/env bash
# Calibrate every supported model sequentially (so speed measurements don't interfere).
set -u
cd ~/MCFG
export PATH=$HOME/.local/bin:$PATH
mkdir -p logs
( . envs/legacy/bin/activate
  python scripts/calibrate_model.py ByteDance/Ouro-1.4B-Thinking --n 36 --len 384 > logs/cal_ouro14.log 2>&1
  python scripts/calibrate_model.py ByteDance/Ouro-2.6B-Thinking --n 36 --len 384 > logs/cal_ouro26.log 2>&1
  python scripts/calibrate_model.py tomg-group-umd/huginn-0125 --n 30 --len 256 --hold-n 4 --hold-len 96 > logs/cal_huginn.log 2>&1 )
( . envs/core/bin/activate
  python scripts/calibrate_model.py thinkingmachines/TML-d24-varloop-research --n 48 --len 384 > logs/cal_tml.log 2>&1 )
echo ALL_DONE > logs/cal_all.done
