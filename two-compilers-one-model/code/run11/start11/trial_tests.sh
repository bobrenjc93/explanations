#!/bin/bash
# trial_tests.sh [NAME]: THE TEST PART OF THE CHAIN, PROVEN ON MADE-UP STATES (work_setup/start11/mk_tests_trial.py
# says which and what must come out): llm/acc/run_all.sh (run_checks.py, then verdict.py) with every kind of job, in
# a scratch root work_setup/start11/NAME. What differs from the chain:
#   the states' trees     made-up test files with the real names (a class that fails, one that does not end, one a
#                         device does not have); decode.py, probe.py, after.py are stubs that pass at once
#   the GPU wrappers      always an UNTIMED job of the queue, 60 s at most; about 45 tickets of a second or two
#   HILL_CORES_JSON       the trial's cores.json: everything on 80-83 (two CPU workers of two cores, two GPU workers)
#   HILL_CLASS_LIMIT_S=15 a class's limit (3600 s on the CPU and 1800 s with the GPU in the chain)
#   verdict.py --not-required programs   (the programs check has nothing to run on a made-up tree)
# At the end: every row's state, what struck it and what was not held, against EXPECT.json; exit 0 when all agree.
H=/home/dev/local/hill11
NAME=${1:-tests_trial_$(date -u +%m%d_%H%M%S)}
R=$H/work_setup/start11/$NAME
export PYTHONPYCACHEPREFIX=$H/work_setup/pycache
say() { echo; echo "=================== $(date -u +%T) $*"; }
say "the scratch task directory"
python3 -I $H/work_setup/start11/mk_tests_trial.py $R || exit 1
export HILL_CORES_JSON=$R/cores.json HILL_CLASS_LIMIT_S=15
cd $R/llm || exit 1
say "acc/run_all.sh --dry-run --lanes 2 --gpu-cores 80-83"
taskset -c 80-83 ./acc/run_all.sh --dry-run --lanes 2 --gpu-cores 80-83 2>&1 | cut -c1-250
say "acc/run_all.sh --lanes 2 --gpu-cores 80-83 (every kind)"
taskset -c 80-83 ./acc/run_all.sh --lanes 2 --gpu-cores 80-83 > $R/run_all.out 2>&1; echo "[run_all.sh: exit $?]"
cut -c1-250 $R/run_all.out
say "a second run: every result is there, nothing is made again"
taskset -c 80-83 ./acc/run_all.sh --lanes 2 --gpu-cores 80-83 > $R/run_all_2.out 2>&1; echo "[run_all.sh again: exit $?]"
grep -c "done in\|FAILED\|NOT RUN" $R/run_all_2.out; grep "CHECKS DONE" $R/run_all_2.out
say "verdict.py --not-required programs, against EXPECT.json"
taskset -c 80-83 python3 -I -B acc/verdict.py --not-required programs > $R/verdict.out 2>&1; cut -c1-400 $R/verdict.out
python3 -I - $R <<'PY'
import json, sys
R = sys.argv[1]
v = json.load(open(f"{R}/llm/acc/out/verdicts.json"))
expect = json.load(open(f"{R}/EXPECT.json"))
rows = {row["name"]: row for side in ("tc", "vm") for row in v["rows"][side]}
bad = 0
for name, want in expect.items():
    row = rows.get(name) or {}
    got = {"state": row.get("state")}
    if "struck" in want:
        got["struck"] = sorted(row.get("struck") or [])
    if "not_held" in want:
        got["not_held"] = sorted(row.get("not_held") or [])
    if "5 tests" in want:
        got["5 tests"] = (row.get("checks") or {}).get("5 tests")
    ok = got == want
    bad += not ok
    print(f"  {name}: {'AS EXPECTED' if ok else 'NOT AS EXPECTED'}: {json.dumps(got)[:700]}" + ("" if ok else f"\n      wanted: {json.dumps(want)[:700]}"))
    print(f"      checks: {json.dumps(row.get('checks'))}; tests: {json.dumps(row.get('tests'))[:500]}")
print("-- the jobs:")
for line in open(f"{R}/llm/acc/out/jobs.jsonl"):
    r = json.loads(line)
    if "tests" in r["job"]:
        print(f"  {r['job']:44s} {r['kind']:5s} rc {r['rc']} {r['seconds']:6.0f} s cores {r['cores']} done {r['done']}" + (f" ERROR {r['error']}" if r.get("error") else ""))
print("TRIAL: " + ("EVERY ROW AS EXPECTED" if not bad else f"{bad} ROW(S) NOT AS EXPECTED"))
sys.exit(1 if bad else 0)
PY
