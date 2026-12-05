#!/bin/bash
# trial_after.sh [NAME]: tools/after.sh llm PROVEN END TO END, on a scratch task directory with fabricated recorded
# states made from the two sides' real trees (work_setup/start10/mk_after_trial.py says which: vm_00 RIGHT, tc_00
# WRONG by two planted defects, tc_01 the same tree again, vm_01 a row the harness did not count). Nothing of the
# experiment's task is touched: the root is work_setup/start10/NAME (HILL_AFTER_ROOT).
# What differs from the chain start.sh arms (`bash tools/after.sh llm`), and why:
#   --no-wait                  the trial's deadline is a minute old; the queue need not be empty (others use it)
#   eager_after.json is there  (a copy of llm/eager.json): step 0 takes NO timed measurement of eager
#   the GPU wrappers           acc/gpu, gpu_lane, gpu_timed of the trial: ONE job at a time, always UNTIMED, limit
#                              600 s, cores 26-31. So check 4's timing ("after") is taken beside other work of the
#                              machine: a speed it reports proves the chain, not the state.
#   HILL_CORES_JSON            the trial's cores.json: CPU work on 76-79 (programs check 76-79, run_states 76-77)
#   HILL_AFTER_JOBS=3          the programs check's processes (6 in the real chain)
#   the private directory      the real one (after.sh opens it and closes it, mode 000); what names an unannounced
#                              program goes to <private>/work/trial_NAME/. AT THE END THIS SCRIPT OPENS IT AGAIN
#                              (chmod 700): tools/preflight10.sh wants it open until start.sh closes it.
# GPU: 8 untimed jobs of the queue (after, decode, xcache, probe on tc_00 and vm_00), one at a time.
H=/home/dev/local/hill10
source $H/work_setup/start10/env.sh
NAME=${1:-after_trial_$(date -u +%m%d_%H%M%S)}
R=$H/work_setup/start10/$NAME
P=/home/dev/local/hill10_private
ME=${HILL_TRIAL_TRANSCRIPT:-/home/dev/.claude/projects/-home-dev-local-d-pytorch/1998cc17-ef1b-46c5-a773-6457f15e47e5/subagents/agent-a4ee1e9afb042be9a.jsonl}
say() { echo; echo "=================== $(date -u +%T) $*"; }
say "the scratch task directory"
python3 -I $H/work_setup/start10/mk_after_trial.py $R --transcript $ME || exit 1
export HILL_AFTER_ROOT=$R HILL_CORES_JSON=$R/cores.json HILL_AFTER_JOBS=3
say "tools/after.sh llm --no-wait --dry-run"
bash $H/tools/after.sh llm --no-wait --dry-run 2>&1 | cut -c1-330
say "tools/after.sh llm --no-wait"
bash $H/tools/after.sh llm --no-wait > $R/after.out 2>&1; echo "[after.sh: exit $?]"
cat $R/after.out | cut -c1-400
say "a second run: every result is there, nothing is made again"
bash $H/tools/after.sh llm --no-wait > $R/after_2.out 2>&1; echo "[after.sh again: exit $?]"
grep -c . $R/after_2.out; tail -8 $R/after_2.out | cut -c1-300
say "the private directory after the chain: mode $(stat -c %a $P) (closed by step 3); opened again for the preflight"
chmod 700 $P; echo "mode $(stat -c %a $P)"
say "what the chain left"
echo "-- $R/work_after:"; ls $R/work_after
echo "-- the jobs of the checks ($R/llm/acc/out/jobs.jsonl):"
python3 -I - $R <<'PY'
import json, sys
R = sys.argv[1]
for line in open(f"{R}/llm/acc/out/jobs.jsonl"):
    r = json.loads(line)
    print(f"  {r['job']:16s} {r['kind']:5s} rc {r['rc']} {r['seconds']:6.0f} s tries {r['tries']} done {r['done']}" + (f" ERROR {r['error']}" if r.get("error") else ""))
v = json.load(open(f"{R}/llm/acc/out/verdicts.json"))
print("-- acc/out/verdicts.json, the rows:")
for side in ("tc", "vm"):
    for row in v["rows"][side]:
        print(f"  {side} {row.get('state')}: " + json.dumps({k: row.get(k) for k in ("name", "why", "failed", "checks", "missing", "programs") if row.get(k) is not None})[:600])
for name in ("unannounced_states_llm.json", "unannounced_states_llm_again.json"):
    d = json.load(open(f"{R}/work_after/{name}"))
    print(f"-- work_after/{name}:")
    for e in d["states"]:
        print("  " + json.dumps({k: e.get(k) for k in ("name", "counted", "result", "again", "wrong", "same_as") if e.get(k) is not None}))
PY
echo "-- the verdict as after.sh printed it ($R/work_after/verdict_llm.txt):"; cat $R/work_after/verdict_llm.txt | cut -c1-400
echo "-- the audit and the tokens of step 0 (the trial's agents.json names this setup agent's own transcript for both sides):"
head -30 $R/work_after/audit_llm.txt | cut -c1-200; head -8 $R/work_after/tokens_llm.txt | cut -c1-200
echo; echo "root $R; names of unannounced programs only under $P/work/trial_$NAME/"
