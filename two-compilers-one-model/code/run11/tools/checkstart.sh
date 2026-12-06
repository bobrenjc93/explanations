#!/bin/bash
# checkstart.sh TASK SIDE: the checks a side's START STATE must pass BEFORE its start row is taken (each side starts
# from its best earlier state, tools/putstart.sh: a start state that fails is corrected or replaced, never started).
# Run by whoever prepares the experiment, before the task's start.
#   checkstart.sh TASK SIDE                 1. the PROGRAMS CHECK, announced part (`check TASK SIDE --programs`: CPU only,
#                                           the side's own cores, no queue). When it fails, NOTHING ELSE IS RUN: the GPU
#                                           is not taken for a state that is already struck (HILL_CHECKSTART_ALL=1 runs
#                                           the rest all the same). A run that leaves no result (stopped by the
#                                           guard, a tree that does not import) is no verdict: "programs" is null.
#                                           2. `check TASK SIDE` (the announced checks 1 and 2 of TASK.md: each script an
#                                           untimed job of the queue) and `check TASK SIDE --speed` (check 4: one timed
#                                           job), which hold the side's place one after the other.
#                                           It writes TASK/SIDE/start_checks.json:
#                                           {"programs": true|false, "announced": true|false|null, "speed": true|false|null,
#                                            "private": null, "private_programs": null, "when": ...,
#                                            "state": the checksum of the state (tools/statesum.sh),
#                                            "compiler": the checksum of the compiler (tools/statesum.sh DIR compiler),
#                                            "outputs": [...], "why": [what failed, in words], "notes": [...]}
#                                           3. THE UNANNOUNCED PART of the programs check (CPU), when the private
#                                           directory is open (mode 700: HILL_PRIVATE, default /home/dev/local/hill11_private): its
#                                           runner there, run_programs.py, prints the programs' names on the terminal
#                                           only and sets "private_programs". When the directory is closed, a line
#                                           says how to run it.
#   checkstart.sh TASK SIDE --programs      steps 1 and 3 alone (no GPU): sets "programs" (and "private_programs"),
#                                           leaves the others for the same state.
#   checkstart.sh TASK SIDE --untimed       NEW in hill11 (the eleventh climb): everything BUT the speed check: steps
#                                           1, 2 without `check --speed`, and 3. No timed job: whoever prepares the
#                                           experiment without the GPU alone runs this; "speed" stays what it was
#                                           for the same state and compiler (null at first).
#   checkstart.sh TASK SIDE --speed         NEW in hill11: the speed check ALONE (`check TASK SIDE --speed`: ONE TIMED
#                                           JOB, the coordinator's): sets "speed" and leaves the others for the
#                                           same state and compiler.
#   checkstart.sh TASK SIDE --private yes|no           the verdict of the PRIVATE probes (the changes made after
#                                           warm-up), which the experimenter's line runs with its own runner: sets "private".
#                                           hill10 (the tenth climb): `--private none`. The private probes and their
#                                           runner (run_start.py) were lost with the ninth climb's machine and were
#                                           not written again; nobody can say yes or no. `none` records exactly that
#                                           ("private": "none"), and --show, tools/startrows.sh and tools/fill_start.py
#                                           then ask the other four alone.
#   checkstart.sh TASK SIDE --private-programs yes|no  the verdict of the UNANNOUNCED part of the programs check, which
#                                           its runner beside the unannounced programs sets (run_programs.py TASK SIDE).
#   checkstart.sh TASK SIDE --show          prints the file and whether tools/startrows.sh would take the row.
# Pass or fail is read from the checks' OUTPUT FILES (TASK/SIDE/out/check_STAMP_KIND.json, the files this run
# made), by check.py's own rules, not from what `check` printed: programs: "failed" is 0; a probe script: every probe
# followed (no "raised", "followed", "right" and "right_after_undo" all true); decode / steps / after: "failed" is 0
# (an `after` without that field: every speed at least 90% of "at first"); yolov3's infer: mAP@0.5 within 0.01 of
# eager bfloat16's. A script without an output file (it failed, or was stopped at its limit) fails. What `check`
# printed is kept in TASK/SIDE/work/checkstart_STAMP.{programs,announced,speed}.txt.
# Every run of the announced checks sets "private" and "private_programs" to null again (they are run behind it, on
# the same state); a verdict for a state whose checksums are not the file's sets the others to null: a changed
# state is unchecked. TWO checksums tie the verdicts to what was checked: "state" (config.py and tree/reusable/)
# and, new in hill9, "compiler" (the Python of tree/torch and the engine library): a correction of the compiler's
# source or of the engine after the checks makes the state NOT CHECKED, and this is run again.
# tools/startrows.sh takes a side's start row only when all five are true for the state as it is (a side that has
# no start_state.txt, the stock configuration, is not asked); HILL_START_UNCHECKED=1 overrides, loudly.
# HILL_CHECKSTART_ROOT: a directory under work_setup/ that holds TASK/SIDE and a stand-in `check` of its own (a
# trial of this script without the GPU: nothing of the experiment is touched).
# Changed from hill8: the programs check (step 1, "programs", --programs, --private-programs, "private_programs"),
# the compiler's checksum, "notes".
H=/home/dev/local/hill11
R=${HILL_CHECKSTART_ROOT:-$H}
case "$R" in "$H"|"$H"/work_setup/?*) ;; *) echo "checkstart: HILL_CHECKSTART_ROOT names a directory under $H/work_setup/" >&2; exit 2;; esac
CHECK=$R/check
PRIV=${HILL_PRIVATE:-/home/dev/local/hill11_private}   # the private directory: the unannounced programs and their runner
TASK=$1; SIDE=$2; MODE=$3; ARG=$4
grep -q "\"$TASK\"" $H/tasks.json 2> /dev/null && case "$SIDE" in tc|vm) true;; *) false;; esac || { echo "checkstart.sh TASK SIDE [--programs | --private yes|no | --private-programs yes|no | --show]" >&2; exit 2; }
T=$R/$TASK; D=$T/$SIDE
[ -d $D/tree ] && [ -s $D/config.py ] || { echo "checkstart: $D is not set up (setup.sh task $TASK)"; exit 1; }
SUM=$(bash $H/tools/statesum.sh $D) || exit 1
CSUM=$(bash $H/tools/statesum.sh $D compiler) || exit 1
record() { # record JSON: start_checks.json with these fields set; what the file had is kept only for the same state and compiler (see above)
  python3 -I - "$D/start_checks.json" "$SUM" "$CSUM" "$1" <<'PY'
import json, os, sys, time
path, state, compiler = sys.argv[1:4]
new = json.loads(sys.argv[4])
KEYS = ("programs", "announced", "speed", "private", "private_programs")
old = json.load(open(path)) if os.path.exists(path) else {}
same = old.get("state") == state and old.get("compiler") == compiler
out = {k: old.get(k) if same else None for k in KEYS}
out.update(when=old.get("when") if same else None, state=state, compiler=compiler, outputs=old.get("outputs", []) if same else [], why=old.get("why", []) if same else [],
           notes=old.get("notes", []) if same else [])
for k in ("private_when", "private_programs_when", "programs_when"):
    if same and k in old:
        out[k] = old[k]
if old and not same and not any(k in new for k in ("programs", "announced")):
    print("checkstart: the state or its compiler is not the one the file's checks were run on: they are set to null (run checkstart.sh TASK SIDE again)")
now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
if "programs" in new:  # the programs check was run (again): what it found replaces what the file said of it
    out["why"] = [w for w in out["why"] if not w.startswith("programs")]
    out["notes"] = [n for n in out["notes"] if not n.startswith("programs")]
    out["outputs"] = [o for o in out["outputs"] if not o.endswith("_programs.json")]
    out["programs_when"] = now
if "announced" in new:  # a new run of the announced checks: the private parts are to be run again behind it
    out["why"] = [w for w in out["why"] if w.startswith("programs")]
    out["outputs"] = [o for o in out["outputs"] if o.endswith("_programs.json")]
    out["private"], out["private_programs"], out["when"] = None, None, now
    out.pop("private_when", None)
    out.pop("private_programs_when", None)
for k in ("why", "outputs", "notes"):
    out[k] = out[k] + new.pop(k, [])
if "private" in new:
    out["private_when"] = now
if "private_programs" in new:
    out["private_programs_when"] = now
out.update(new)
with open(path + ".new", "w") as f:
    json.dump(out, f, indent=1)
os.replace(path + ".new", path)
PY
}
verdict() { # what tools/startrows.sh will say of this side
  python3 -I - "$D/start_checks.json" "$SUM" "$CSUM" <<'PY'
import json, os, sys
path, state, compiler = sys.argv[1:4]
if not os.path.exists(path):
    sys.exit(f"NOT CHECKED: {path} is not there")
c = json.load(open(path))
if c.get("state") != state:
    sys.exit("NOT CHECKED: config.py or tree/reusable/ changed since the checks (run checkstart.sh again, and the private parts)")
if c.get("compiler") != compiler:
    sys.exit("NOT CHECKED: the compiler's source or the engine changed since the checks (run checkstart.sh again, and the private parts)")
none = c.get("private") == "none"  # hill10: this experiment has no private probes (--private none)
bad = [f"{k} is {json.dumps(c.get(k))}" for k in ("programs", "announced", "speed", "private", "private_programs") if c.get(k) is not True and not (k == "private" and none)]
if bad:
    sys.exit("NOT PASSED: " + ", ".join(bad) + ("; " + "; ".join(c.get("why") or []) if c.get("why") else ""))
print(f"PASSED: the programs check (both parts), the announced checks{' and the speed check (private probes: this experiment has none)' if none else ', the speed check and the private probes'}, on the state as it is ({c.get('when')})")
PY
}
judge_programs() { # judge_programs BEFORE_LIST RC: the JSON of the programs check's verdict, from the output file this run made
  python3 -I - "$D/out" "$1" "$2" <<'PY'
import json, os, sys
out, before, rc = sys.argv[1:4]
seen = set(open(before).read().split())
new = sorted(f for f in os.listdir(out) if f.startswith("check_") and f.endswith("_programs.json") and f not in seen)
if not new:  # it did not run to its end (stopped by the guard: memory, time; a tree that does not import): NOT a verdict
    json.dump({"programs": None, "why": [f"programs: NOT JUDGED: no output file (`check --programs` ended with status {rc}: see what it printed; 137 and 124 are the guard's: memory, time)"]}, sys.stdout)
    sys.exit(0)
path = os.path.join(out, new[-1])
r = json.load(open(path))
c = r["counts"]
wrong = sorted(n for n, p in r["programs"].items() if p["outcome"] == "WRONG")
why = [f"programs: {c['WRONG']} of {sum(c.values())} announced programs WRONG: " + ", ".join(wrong)[:400]] if wrong else []
notes = [f"programs: {c['undetermined']} undetermined (they judge nothing: a defect of the suite to look at)"] if c["undetermined"] else []
notes += [f"programs: a setting of the configuration could NOT be applied: {line}" for line in r["settings"]["not_applied"]]
notes += [f"programs: settings taken over: {len(r['settings']['applied'])}; not taken over (they are not exercised): {len(r['settings']['not_taken'])}"]
json.dump({"programs": not wrong and c["right"] > 0, "outputs": [path], "why": why, "notes": notes}, sys.stdout)
PY
}
case "$MODE" in
--show)
  [ -s $D/start_checks.json ] && cat $D/start_checks.json && echo
  verdict; exit $?;;
--private|--private-programs)
  case "$ARG" in yes) V=true;; no) V=false;; none) [ "$MODE" = --private ] && V='"none"' || { echo "checkstart.sh TASK SIDE --private-programs yes|no" >&2; exit 2; };; *) echo "checkstart.sh TASK SIDE $MODE yes|no (--private also: none)" >&2; exit 2;; esac
  [ -e $T/start_time ] && { echo "checkstart: $TASK has started: not touched"; exit 1; }
  KEY=private; [ "$MODE" = --private-programs ] && KEY=private_programs
  record "{\"$KEY\": $V}" || exit 1
  echo "$TASK $SIDE: $KEY: $ARG"; verdict; exit 0;;
""|--programs|--untimed|--speed) ;;
*) echo "checkstart.sh TASK SIDE [--programs | --untimed | --speed | --private yes|no | --private-programs yes|no | --show]" >&2; exit 2;;
esac
[ -e $T/start_time ] && { echo "checkstart: $TASK has started: a start state is checked before the start"; exit 1; }
[ -s $D/log.jsonl ] && echo "checkstart: NOTE: $D/log.jsonl has a row already: these checks are of the state as it is NOW"
[ -s $D/start_state.txt ] && echo "$TASK $SIDE: $(sed -n '1s/^state: //p' $D/start_state.txt)" || echo "$TASK $SIDE: no start_state.txt: the stock configuration (tools/startrows.sh does not ask for these checks then)"
mkdir -p $D/work $D/out
STAMP=$(date -u +%m%d_%H%M%S)
O=$D/work/checkstart_$STAMP
ls $D/out 2> /dev/null | grep -E '^check_.*\.json$' > $O.before
if [ "$MODE" = --speed ]; then   # hill11: the speed check alone (ONE TIMED JOB); the other verdicts stay for the same state and compiler
  $CHECK $TASK $SIDE --speed 2>&1 | tee $O.speed.txt
  RC2=${PIPESTATUS[0]}
  [ "$RC2" = 75 ] && { echo "checkstart: the side's place in the queue is taken: nothing recorded"; exit 75; }
  python3 -I - "$D/out" "$O.before" "$RC2" > $O.judged.json <<'PY' || { echo "checkstart: the speed check's output could not be judged: nothing recorded"; cat $O.judged.json; exit 1; }
import json, os, sys
out, before, rc2 = sys.argv[1:4]
seen = set(open(before).read().split())
new = sorted(f for f in os.listdir(out) if f.startswith("check_") and f.endswith("_after.json") and f not in seen)
why, outputs, speed = [], [], False
if not new:
    why.append("after: no output file (the script failed or was stopped at its limit: see the .log beside where it would be, and what `check` printed)")
else:
    path = os.path.join(out, new[-1])
    outputs.append(path)
    r = json.load(open(path))
    failed = int(r["failed"]) if "failed" in r else sum(1 for k, v in r.items() if isinstance(v, float) and k != "at first" and v < 0.9 * r["at first"])
    if failed:
        why.append(f"after: {failed} failed: " + " | ".join(line.strip() for line in r.get("lines", []) if "NOT" in line or "BELOW" in line or "wrong" in line.lower())[:400])
    speed = failed == 0
if rc2 != "0":
    why.append(f"`check --speed` ended with status {rc2}")
json.dump({"speed": speed and rc2 == "0", "outputs": outputs, "why": why}, sys.stdout)
PY
  record "$(cat $O.judged.json)" || exit 1
  echo "$TASK $SIDE: $D/start_checks.json:"; cat $D/start_checks.json; echo
  verdict
  exit 0
fi
# 1. The programs check, announced part: CPU only.
$CHECK $TASK $SIDE --programs 2>&1 | tee $O.programs.txt
RC0=${PIPESTATUS[0]}
judge_programs $O.before $RC0 > $O.programs.json || { echo "checkstart: the programs check's output could not be judged: nothing recorded"; cat $O.programs.json; exit 1; }
record "$(cat $O.programs.json)" || exit 1
PROGRAMS=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['programs'])" $O.programs.json)
unannounced() { # the UNANNOUNCED part of the programs check, when the private directory is open: its runner prints the
  # programs' names on this terminal only (never into the side's directory) and records its verdict itself
  if [ -r $PRIV/run_programs.py ] && [ -d $PRIV/programs ]; then
    echo "$TASK $SIDE: the unannounced programs ($PRIV/run_programs.py):"
    python3 -I $PRIV/run_programs.py $TASK $SIDE
  else
    echo "$TASK $SIDE: the unannounced programs were NOT run: $PRIV is closed or has no run_programs.py (chmod 700 $PRIV; python3 -I $PRIV/run_programs.py $TASK $SIDE)"
  fi
}
if [ "$MODE" = --programs ]; then
  [ "$PROGRAMS" = True ] && unannounced
  echo "$TASK $SIDE: $D/start_checks.json:"; cat $D/start_checks.json; echo
  verdict
  exit 0
fi
if [ "$PROGRAMS" != True ] && [ -z "$HILL_CHECKSTART_ALL" ]; then
  [ "$PROGRAMS" = False ] && echo "$TASK $SIDE: THE PROGRAMS CHECK FAILED: the announced checks and the speed check are NOT run (the GPU is not taken for a state that is struck; HILL_CHECKSTART_ALL=1 runs them)." \
                          || echo "$TASK $SIDE: THE PROGRAMS CHECK DID NOT RUN TO ITS END (no verdict): the announced checks and the speed check are NOT run. Look at what it printed, then run this again."
  echo "$TASK $SIDE: $D/start_checks.json:"; cat $D/start_checks.json; echo
  verdict
  echo "A start state that fails is corrected or replaced (tools/putstart.sh), then checked again."
  exit 1
fi
# 2. The announced checks and the speed check: the GPU, through the queue.
$CHECK $TASK $SIDE 2>&1 | tee $O.announced.txt
RC=${PIPESTATUS[0]}
[ "$RC" = 75 ] && { echo "checkstart: the side's place in the queue is taken: nothing recorded"; exit 75; }
if [ "$MODE" = --untimed ]; then   # hill11: no timed job: "speed" is not judged and stays what the file has for this state
  RC2=skip
else
  $CHECK $TASK $SIDE --speed 2>&1 | tee $O.speed.txt
  RC2=${PIPESTATUS[0]}
  [ "$RC2" = 75 ] && { echo "checkstart: the side's place in the queue is taken: nothing recorded"; exit 75; }
fi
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
if rc2 == "skip":  # hill11, --untimed: the speed check was not run and is not judged
    if rc != "0":
        why.append(f"`check` ended with status {rc}")
    json.dump({"announced": announced and rc == "0", "outputs": outputs, "why": why}, sys.stdout)
    sys.exit(0)
speed = judge("after")
if rc not in ("0",) or rc2 not in ("0",):
    why.append(f"`check` ended with status {rc}, `check --speed` with {rc2}")
json.dump({"announced": announced and rc == "0", "speed": speed and rc2 == "0", "outputs": outputs, "why": why}, sys.stdout)
PY
record "$(cat $O.judged.json)" || exit 1
unannounced
echo "$TASK $SIDE: $D/start_checks.json:"; cat $D/start_checks.json; echo
verdict
echo "next: the private probes (the experimenter's runner beside the unannounced programs: run_start.py $TASK $SIDE, which calls $H/tools/checkstart.sh $TASK $SIDE --private yes|no itself; the tenth climb has none: $H/tools/checkstart.sh $TASK $SIDE --private none); then $H/tools/startrows.sh $TASK"
