#!/usr/bin/env bash
# Run the test suites (toy in core env, real models in their envs) and write results/tests.json.
cd ~/MCFG; export PATH=$HOME/.local/bin:$PATH; mkdir -p results
run() { ( . envs/$1/bin/activate; shift; python -m pytest -q "$@" 2>&1 | tail -1 ); }
a=$(run core tests/ --ignore=tests/test_real_models.py --ignore=tests/test_real_tml.py)
b=$(run legacy tests/test_real_models.py)
c=$(run core tests/test_real_tml.py)
python3 - "$a" "$b" "$c" <<'PY'
import json, re, sys, time
tot = {"passed": 0, "failed": 0, "skipped": 0}
suites = {}
for name, line in zip(["toy + unit", "Huginn + Ouro (real)", "TML (real)"], sys.argv[1:]):
    d = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|error)", line)}
    suites[name] = {"summary": line, **d}
    for k in tot: tot[k] += d.get(k, 0)
    tot["failed"] += d.get("error", 0)
json.dump({"t": time.time(), **tot, "suites": suites}, open("results/tests.json", "w"))
print(tot)
PY
