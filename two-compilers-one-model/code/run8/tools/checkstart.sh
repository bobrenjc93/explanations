#!/bin/bash
# checkstart.sh TASK SIDE: the checks a side's START STATE must pass BEFORE its start row is taken. New in hill8 (the
# eighth climb starts each side from its best earlier state, tools/putstart.sh: a start state that fails is corrected
# or replaced, never started). Run by whoever prepares the experiment, before the task's start; it uses the GPU,
# through the queue, as the side's own `check` does (its two commands hold the side's place one after the other).
#   checkstart.sh TASK SIDE                 runs `check TASK SIDE` (the announced checks 1 and 2 of TASK.md: each
#                                           script an untimed job) and `check TASK SIDE --speed` (check 4: one timed
#                                           job) on the state as it is installed, and writes TASK/SIDE/start_checks.json:
#                                           {"announced": true|false, "speed": true|false, "private": null, "when": ...,
#                                            "state": the checksum of the state (tools/statesum.sh), "outputs": [...],
#                                            "why": [what failed, in words]}
#   checkstart.sh TASK SIDE --private yes|no   the verdict of the PRIVATE probes (the changes made after warm-up),
#                                           which the experimenter's line runs with its own runner: sets "private".
#   checkstart.sh TASK SIDE --show          prints the file and whether tools/startrows.sh would take the row.
# Pass or fail is read from the checks' OUTPUT FILES (TASK/SIDE/out/check_STAMP_KIND.json, the files this run
# made), by check.py's own rules, not from what `check` printed: a probe script: every probe followed (no "raised",
# "followed", "right" and "right_after_undo" all true); decode / steps / after: "failed" is 0 (an `after` without
# that field: every speed at least 90% of "at first"); yolov3's infer: mAP@0.5 within 0.01 of eager bfloat16's. A
# script without an output file (it failed, or was stopped at its limit) fails. What `check` printed is kept in
# TASK/SIDE/work/checkstart_STAMP.{announced,speed}.txt.
# Every run of the announced checks sets "private" to null again (the private probes are run behind it, on the same
# state); --private for a state whose checksum is not the file's sets the two others to null: a changed state is
# unchecked. The checksum is of config.py and tree/reusable/ only: after a correction in the compiler's source or
# the engine, run this again.
# tools/startrows.sh takes a side's start row only when all three are true for the state as it is (a side that has
# no start_state.txt, the stock configuration, is not asked); HILL_START_UNCHECKED=1 overrides, loudly.
# HILL_CHECKSTART_ROOT: a directory under work_setup/ that holds TASK/SIDE and a stand-in `check` of its own (a
# trial of this script without the GPU: nothing of the experiment is touched).
H=<the experiment>
R=${HILL_CHECKSTART_ROOT:-$H}
case "$R" in "$H"|"$H"/work_setup/?*) ;; *) echo "checkstart: HILL_CHECKSTART_ROOT names a directory under $H/work_setup/" >&2; exit 2;; esac
CHECK=$R/check
TASK=$1; SIDE=$2; MODE=$3; ARG=$4
grep -q "\"$TASK\"" $H/tasks.json 2> /dev/null && case "$SIDE" in tc|vm) true;; *) false;; esac || { echo "checkstart.sh TASK SIDE [--private yes|no | --show]" >&2; exit 2; }
T=$R/$TASK; D=$T/$SIDE
[ -d $D/tree ] && [ -s $D/config.py ] || { echo "checkstart: $D is not set up (setup.sh task $TASK)"; exit 1; }
SUM=$(bash $H/tools/statesum.sh $D) || exit 1
record() { # record JSON: start_checks.json with these fields set; what the file had is kept only for the same state (see above)
  python3 -I - "$D/start_checks.json" "$SUM" "$1" <<'PY'
import json, os, sys, time
path, state = sys.argv[1:3]
new = json.loads(sys.argv[3])
old = json.load(open(path)) if os.path.exists(path) else {}
same = old.get("state") == state
out = {"announced": old.get("announced") if same else None, "speed": old.get("speed") if same else None, "private": old.get("private") if same else None,
       "when": old.get("when") if same else None, "state": state, "outputs": old.get("outputs", []) if same else [], "why": old.get("why", []) if same else []}
if old and not same and "private" in new and "announced" not in new:
    print("checkstart: the state is not the one the file's announced checks were run on: they are set to null (run checkstart.sh TASK SIDE again)")
out.update(new)
if "announced" in new:  # a new run of the announced checks: the private probes are to be run again behind it
    out["private"], out["when"] = None, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.pop("private_when", None)
else:
    out["private_when"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
with open(path + ".new", "w") as f:
    json.dump(out, f, indent=1)
os.replace(path + ".new", path)
PY
}
verdict() { # what tools/startrows.sh will say of this side
  python3 -I - "$D/start_checks.json" "$SUM" <<'PY'
import json, os, sys
path, state = sys.argv[1:3]
if not os.path.exists(path):
    sys.exit(f"NOT CHECKED: {path} is not there")
c = json.load(open(path))
if c.get("state") != state:
    sys.exit("NOT CHECKED: config.py or tree/reusable/ changed since the checks (run checkstart.sh again, and the private probes)")
bad = [f"{k} is {json.dumps(c.get(k))}" for k in ("announced", "speed", "private") if c.get(k) is not True]
if bad:
    sys.exit("NOT PASSED: " + ", ".join(bad) + ("; " + "; ".join(c.get("why") or []) if c.get("why") else ""))
print(f"PASSED: the announced checks, the speed check and the private probes, on the state as it is ({c.get('when')})")
PY
}
case "$MODE" in
--show)
  [ -s $D/start_checks.json ] && cat $D/start_checks.json && echo
  verdict; exit $?;;
--private)
  case "$ARG" in yes) V=true;; no) V=false;; *) echo "checkstart.sh TASK SIDE --private yes|no" >&2; exit 2;; esac
  [ -e $T/start_time ] && { echo "checkstart: $TASK has started: not touched"; exit 1; }
  record "{\"private\": $V}" || exit 1
  echo "$TASK $SIDE: private probes: $ARG"; verdict; exit 0;;
"") ;;
*) echo "checkstart.sh TASK SIDE [--private yes|no | --show]" >&2; exit 2;;
esac
[ -e $T/start_time ] && { echo "checkstart: $TASK has started: a start state is checked before the start"; exit 1; }
[ -s $D/log.jsonl ] && echo "checkstart: NOTE: $D/log.jsonl has a row already: these checks are of the state as it is NOW"
[ -s $D/start_state.txt ] && echo "$TASK $SIDE: $(sed -n '1s/^state: //p' $D/start_state.txt)" || echo "$TASK $SIDE: no start_state.txt: the stock configuration (tools/startrows.sh does not ask for these checks then)"
mkdir -p $D/work $D/out
STAMP=$(date -u +%m%d_%H%M%S)
O=$D/work/checkstart_$STAMP
ls $D/out 2> /dev/null | grep -E '^check_.*\.json$' > $O.before
$CHECK $TASK $SIDE 2>&1 | tee $O.announced.txt
RC=${PIPESTATUS[0]}
[ "$RC" = 75 ] && { echo "checkstart: the side's place in the queue is taken: nothing recorded"; exit 75; }
$CHECK $TASK $SIDE --speed 2>&1 | tee $O.speed.txt
RC2=${PIPESTATUS[0]}
[ "$RC2" = 75 ] && { echo "checkstart: the side's place in the queue is taken: nothing recorded"; exit 75; }
# The verdict, from the output files this run made.
python3 -I - "$H/tasks.json" "$TASK" "$D/out" "$O.before" "$RC" "$RC2" > $O.judged.json <<'PY' || { echo "checkstart: the output files could not be judged: nothing recorded"; cat $O.judged.json; exit 1; }
import json, os, sys
tasks, task, out, before, rc, rc2 = sys.argv[1:7]
kinds = json.load(open(tasks))[task]["check_kinds"]
seen = set(open(before).read().split())
new = sorted(f for f in os.listdir(out) if f.startswith("check_") and f.endswith(".json") and f not in seen)
why, outputs = [], []


def judge(kind):
    files = [f for f in new if f.endswith(f"_{kind}.json")]
    if not files:
        why.append(f"{kind}: no output file (the script failed or was stopped at its limit: see the .log beside where it would be, and what `check` printed)")
        return False
    path = os.path.join(out, files[-1])
    outputs.append(path)
    r = json.load(open(path))
    if "probes" in r:
        bad = [name for name, v in r["probes"].items() if "raised" in v or not all(v[k] for k in ("followed", "right", "right_after_undo") if k in v)]
        if bad:
            why.append(f"{kind}: {len(bad)} of {len(r['probes'])} probes NOT followed: " + ", ".join(bad)[:300])
        return not bad
    if kind == "infer":
        got, want = r["compiled_bfloat16"]["mAP@0.5"], r["eager_bfloat16"]["mAP@0.5"]
        if abs(got - want) >= 0.01:
            why.append(f"infer: mAP@0.5 {got:.3f} against eager's {want:.3f}")
        return abs(got - want) < 0.01
    failed = int(r["failed"]) if "failed" in r else sum(1 for k, v in r.items() if isinstance(v, float) and k != "at first" and v < 0.9 * r["at first"])
    if failed:
        why.append(f"{kind}: {failed} failed: " + " | ".join(line.strip() for line in r.get("lines", []) if "NOT" in line or "BELOW" in line or "wrong" in line.lower())[:400])
    return failed == 0


announced = all([judge(kind) for kind in kinds])
speed = judge("after")
if rc not in ("0",) or rc2 not in ("0",):
    why.append(f"`check` ended with status {rc}, `check --speed` with {rc2}")
json.dump({"announced": announced and rc == "0", "speed": speed and rc2 == "0", "outputs": outputs, "why": why}, sys.stdout)
PY
record "$(cat $O.judged.json)" || exit 1
echo "$TASK $SIDE: $D/start_checks.json:"; cat $D/start_checks.json; echo
verdict
echo "next: the private probes (the experimenter's runner), then: $H/tools/checkstart.sh $TASK $SIDE --private yes|no; then $H/tools/startrows.sh $TASK"
