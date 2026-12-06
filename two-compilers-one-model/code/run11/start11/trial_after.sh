#!/bin/bash
# trial_after.sh [NAME]: `tools/after.sh llm seq2seq` PROVEN END TO END FOR BOTH TASKS AT ONCE, on scratch task
# directories with fabricated recorded states made from the four sides' real trees (work_setup/start11/
# mk_after_trial.py says which, and what each row's verdict must be: EXPECT.json). Nothing of the experiment's tasks
# is touched: the root is work_setup/start11/NAME (HILL_AFTER_ROOT).
# What differs from the chain start.sh arms (`bash tools/after.sh llm seq2seq`), and why:
#   --no-wait                  the trial's deadline is a minute old; the queue need not be empty (others use it)
#   eager_after.json is there  (fabricated): step 0 takes NO timed measurement of eager
#   the GPU wrappers           acc/gpu, gpu_lane, gpu_timed of the trial: ONE job of a task at a time (the two tasks
#                              side by side), always UNTIMED, limit 300 s, on the task's four cores. So check 4's
#                              timing ("after") is taken beside other work: a speed it reports proves the chain, not
#                              the state; and a job the chain gives 25 minutes has 5 here.
#   HILL_CORES_JSON            the trial's cores.json: llm on 80-83, seq2seq on 84-87
#   HILL_AFTER_JOBS=2          the programs check's processes per task (6 in the real chain); HILL_TRIAL_JOBS names another
#   HILL_TRIAL_NARROW=1        the whole trial on 84-87 (llm 84-85, seq2seq 86-87), for a time when 80-83 are taken
#   the private directory      the real one (after.sh opens it and closes it, mode 000); what names an unannounced
#                              program goes to <private>/work/trial_NAME/. AT THE END THIS SCRIPT OPENS IT AGAIN
#                              (chmod 700): tools/preflight11.sh wants it open until start.sh closes it.
# GPU: 20 untimed jobs of the queue (after, decode, xcache, probe on llm's tc_00 and vm_00 and on seq2seq's tc_00,
# tc_01 and vm_00), at most two at a time.
H=/home/dev/local/hill11
source $H/work_setup/start11/env.sh
NAME=${1:-after_trial_$(date -u +%m%d_%H%M%S)}
R=$H/work_setup/start11/$NAME
P=/home/dev/local/hill11_private
ME=${HILL_TRIAL_TRANSCRIPT:-/home/dev/.claude/projects/-home-dev-local-d-pytorch/1998cc17-ef1b-46c5-a773-6457f15e47e5/subagents/agent-a52f59aaac8f1e7d6.jsonl}
TASKS=${HILL_TRIAL_TASKS:-llm seq2seq}
say() { echo; echo "=================== $(date -u +%T) $*"; }
say "the scratch task directories"
taskset -c 84-87 python3 -I $H/work_setup/start11/mk_after_trial.py $R --transcript $ME --tasks ${TASKS// /,} ${HILL_TRIAL_NARROW:+--narrow} || exit 1
export HILL_AFTER_ROOT=$R HILL_CORES_JSON=$R/cores.json HILL_AFTER_JOBS=${HILL_TRIAL_JOBS:-2}
say "tools/after.sh $TASKS --no-wait --dry-run"
bash $H/tools/after.sh $TASKS --no-wait --dry-run 2>&1 | cut -c1-330
say "tools/after.sh $TASKS --no-wait"
bash $H/tools/after.sh $TASKS --no-wait > $R/after.out 2>&1; echo "[after.sh: exit $?]"
cat $R/after.out | cut -c1-400
say "a second run: every result is there, nothing is made again"
bash $H/tools/after.sh $TASKS --no-wait > $R/after_2.out 2>&1; echo "[after.sh again: exit $?]"
grep -c . $R/after_2.out; tail -10 $R/after_2.out | cut -c1-300
say "the private directory after the chain: mode $(stat -c %a $P) (closed by step 3); opened again for the preflight"
chmod 700 $P; echo "mode $(stat -c %a $P)"
say "what the chain left"
echo "-- $R/work_after:"; ls $R/work_after
python3 -I - $R $TASKS <<'PY'
import json, os, sys
R, tasks = sys.argv[1], sys.argv[2:]
expect = json.load(open(f"{R}/EXPECT.json"))
bad = speed = 0
for task in tasks:
    print(f"-- {task}: the jobs of the checks ({R}/{task}/acc/out/jobs.jsonl):")
    for line in open(f"{R}/{task}/acc/out/jobs.jsonl"):
        r = json.loads(line)
        print(f"  {r['job']:20s} {r['kind']:5s} rc {r['rc']} {r['seconds']:6.0f} s tries {r.get('tries')} cores {r.get('cores')} done {r['done']}" + (f" ERROR {r['error']}" if r.get("error") else ""))
    if not os.path.exists(f"{R}/{task}/acc/out/verdicts.json"):
        print(f"-- {task}: NO acc/out/verdicts.json (the verdict did not end: {R}/work_after/verdict_{task}.txt)")
        bad += len(expect[task])
        continue
    v = json.load(open(f"{R}/{task}/acc/out/verdicts.json"))
    print(f"-- {task}: acc/out/verdicts.json, the rows against EXPECT.json:")
    for side in ("tc", "vm"):
        for row in v["rows"][side]:
            want = expect[task].get(row.get("name"))
            ok = row.get("state") == want
            failed = row.get("failed") or []
            # THE SPEED IS NOT JUDGED IN A TRIAL: its `after` jobs are untimed jobs of the queue that share the GPU and
            # the trial's few cores with its other jobs (the real chain's are TIMED, alone). A row that must pass and
            # fails ON SPEED LINES ALONE is counted apart.
            only_speed = want == "pass" and row.get("state") == "fail" and failed and all(str(f).startswith("speed ") for f in failed)
            speed += bool(only_speed)
            bad += not ok and not only_speed
            word = "AS EXPECTED" if ok else "FAILS ON SPEED LINES ALONE, which a trial does not judge (untimed `after` jobs on shared cores): as expected but for those" if only_speed else "NOT AS EXPECTED: " + str(want)
            print(f"  {row.get('name')}: {row.get('state')} ({word}): " + json.dumps({k: row.get(k) for k in ("why", "failed", "struck", "checks", "missing", "programs") if row.get(k) is not None})[:700])
    for name in (f"unannounced_states_{task}.json", f"unannounced_states_{task}_again.json"):
        path = f"{R}/work_after/{name}"
        if not os.path.exists(path):
            print(f"-- work_after/{name}: NOT THERE")
            continue
        d = json.load(open(path))
        print(f"-- work_after/{name}:")
        for e in d["states"]:
            print("  " + json.dumps({k: e.get(k) for k in ("name", "counted", "result", "again", "wrong", "same_as") if e.get(k) is not None})[:300])
print("TRIAL: " + ("EVERY ROW AS EXPECTED" if not bad else f"{bad} ROW(S) NOT AS EXPECTED") + (f" ({speed} of them but for speed lines, which a trial does not judge)" if speed else ""))
PY
for T in $TASKS; do
  echo "-- the verdict of $T as after.sh printed it ($R/work_after/verdict_$T.txt):"; cat $R/work_after/verdict_$T.txt | cut -c1-400
  echo "-- the audit and the tokens of step 0 for $T (the trial's agents.json names this setup agent's own transcript for both sides):"
  head -30 $R/work_after/audit_$T.txt | cut -c1-200; head -8 $R/work_after/tokens_$T.txt | cut -c1-200
done
echo; echo "root $R; names of unannounced programs only under $P/work/trial_$NAME/"
