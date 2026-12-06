#!/bin/bash
# trial_start.sh [CORES]: tools/preflight11.sh and start.sh PROVEN UNDER HILL_DRY FOR BOTH TASKS, in a root of its
# own under work_dry/ (the harness's dry run: tools/dry_excl.sh, dry_shared.sh, dry_bench.py; no GPU, no torch,
# time compressed 30 times; CORES, default 86-87, are the trial's only cores). Nothing of the experiment is
# touched: the real tasks are not started. The tenth's work_setup/start10/trial_start.sh did this for ONE task;
# new here: two tasks, one of them a stock start, one start for both. What it shows, in order:
#   A  the preflight on two empty dry tasks: MISSING lines, exit 1; start.sh llm seq2seq refuses and writes
#      nothing; start.sh llm ALONE refuses too (seq2seq is set up and not named)
#   B  the eager references and the start rows of the four sides by the harness's own `measure` (dry), which makes
#      each tree's snapshot commit; the other files a start needs put in (copies of the real texts, the marked
#      places of the READMEs filled as the coordinator will fill them)
#   C  the preflight of each task: CLEAN, exit 0
#   D  things broken one at a time, each a MISSING line of the task it is in, and start.sh refuses BOTH tasks:
#      a file changed in a tree after its start row; a second official row; a placeholder in TASK.md; a closed
#      private directory; NEW: a README's marked place still NOT WRITTEN YET (llm); a start_state.txt in the
#      stock task; a module in the stock task's reusable/
#   E  start.sh llm seq2seq: ONE start_time and ONE deadline (start + 10800) for the four sides, the private
#      directory closed, the four briefs and descriptions printed; a second start.sh refuses
#   F  what reads the start: `measure --official` of a side of each task refuses a short note and takes one that
#      explains; its row's handed_time is behind the start; an official after the deadline is refused
H=/home/dev/local/hill11
source $H/work_setup/start11/env.sh
CORES=${1:-86-87}
export HILL_DRY=1 HILL_DRY_ROOT=$H/work_dry/start11_trial_$(date -u +%m%d_%H%M%S) HILL_DRY_SCALE=30
R=$HILL_DRY_ROOT
mkdir -p $R
printf '{"timed": "%s", "llm": {"tc": "%s", "vm": "%s"}, "seq2seq": {"tc": "%s", "vm": "%s"}, "spare": {"tc": "%s", "vm": "%s"}}\n' $CORES $CORES $CORES $CORES $CORES $CORES $CORES > $R/cores.json
export HILL_CORES_JSON=$R/cores.json HILL_PRIVATE=$R/private
TASKS="llm seq2seq"
say() { echo; echo "=================== $*"; }
pre() { local n=$1 t rc; for t in $TASKS; do bash $H/tools/preflight11.sh $t > $R/preflight_${n}_$t.txt 2>&1; rc=$?; echo "[preflight11 $t $n: exit $rc] $(grep -c '^OK' $R/preflight_${n}_$t.txt) OK, $(grep -c '^MISSING' $R/preflight_${n}_$t.txt) MISSING; last line: $(tail -1 $R/preflight_${n}_$t.txt)"; done; }
missing() { cat $R/preflight_$1_*.txt | grep "^MISSING" | cut -c1-${2:-230}; }
started() { ls $R/llm/start_time $R/llm/tc/deadline $R/llm/vm/deadline $R/seq2seq/start_time $R/seq2seq/tc/deadline $R/seq2seq/vm/deadline 2> /dev/null | wc -l; }
start() { bash $H/start.sh "$@" > $R/start_$N.txt 2>&1; echo "[start.sh $*: exit $?] $(tail -1 $R/start_$N.txt | cut -c1-220); files of a start written: $(started) of 6"; }
for t in $TASKS; do
  mkdir -p $R/$t/work
  for s in tc vm; do
    d=$R/$t/$s
    mkdir -p $d/tree/torch/vm/reference $d/tree/reusable $d/boot $d/work
    echo 'x = 1' > $d/tree/torch/a.py
    echo '"""Reusable pieces (a trial)."""' > $d/tree/reusable/__init__.py
    printf 'def build(model, inputs, other):\n    return model\n' > $d/config.py
    cp $d/config.py $d/start_config.py
  done
  cp $H/$t/vm/tree/torch/vm/SKILL.md $R/$t/vm/tree/torch/vm/SKILL.md
  cp $H/$t/vm/tree/torch/vm/reference/*.md $R/$t/vm/tree/torch/vm/reference/
done
echo "root $R (cores $CORES)"

say "A  two empty dry tasks: the preflight, then start.sh"
pre A
missing A 150 | head -6; echo "   ..."
N=A; start llm seq2seq
N=A2; start llm

say "B  the eager references and the start rows by the harness's own measure (dry), and the files a start needs"
for t in $TASKS; do
  $H/measure $t eager > $R/measure_eager_$t.txt 2>&1; echo "[measure $t eager: exit $?]"
  for s in tc vm; do
    NOTE="start: the stock configuration, the model as it is written"
    [ $t = llm ] && NOTE="start: its state of the tenth climb without what its reading refused (a trial)"
    $H/measure $t $s --official "$NOTE" > $R/measure_start_${t}_$s.txt 2>&1
    echo "[measure $t $s --official: exit $?] $(grep -c . $R/$t/$s/log.jsonl) row(s); commits in its tree: $(git --no-optional-locks -C $R/$t/$s/tree rev-list --count HEAD 2> /dev/null)"
  done
done
for t in $TASKS; do
  T=$R/$t
  for s in tc vm; do
    d=$T/$s
    mkdir -p $d/prior/published $d/reference $d/examples
    echo "== a trial survey" > $d/as_written.txt
    echo "# prior (a trial)" > $d/prior/README.md
    echo "# PROF (a trial)" > $d/PROF.md
    # the real README, its marked places filled as the coordinator will fill them
    python3 -I - $H/$t/$s/README.md $d/README.md <<'PY'
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r"  \(NOT WRITTEN YET: the table[^\n]*\n", "  | kernel | us a step | (a trial) |\n  | a | 1 | |\n  | b | 2 | |\n  | c | 3 | |\n", s)
s = re.sub(r"  \(NOT WRITTEN YET: the engine's text[^\n]*\n", "  (a trial: the engine's text)\n", s)
open(sys.argv[2], "w").write(s)
PY
  done
  cp $H/$t/vm/SKILL.md $H/$t/vm/skill_source.txt $T/vm/; echo "# SKILL (a trial)" > $T/tc/SKILL.md
  if [ $t = llm ]; then
    for s in tc vm; do echo "state: a trial state" > $T/$s/start_state.txt; mkdir -p $T/$s/prior/tenth; echo "a trial reading" > $T/$s/prior/tenth/reading.txt; done
    mkdir -p $T/tc/prior/restoration; for f in journal.md log.jsonl SUMMARY.txt; do echo trial > $T/tc/prior/restoration/$f; done
  fi
  cp $H/prompt_tc_$t.txt $H/prompt_vm_$t.txt $R/
  mkdir -p $T/acc $T/programs
  for f in probe.py decode.py after.py run_all.sh run_checks.py verdict.py states.py; do : > $T/acc/$f; done
  for i in $(seq 1 91); do : > $T/programs/p$i.py; done
  python3 -I - $H $T $t <<'PY'
import json, os, sys
H, T, task = sys.argv[1:4]
row = {s: next(r for r in map(json.loads, open(f"{T}/{s}/log.jsonl")) if r.get("kind") == "official") for s in ("tc", "vm")}
a, b = "<!-- start rows: written by tools/fill_start.py -->\n", "<!-- end of start rows -->\n"
real = f"{H}/{task}/TASK.md"
if os.path.exists(real) and a in open(real).read():
    text = open(real).read()
else:  # the task's TASK.md is not written yet: a stand-in with what the preflight asks of a stock task's
    text = f"# Task {task} (A STAND-IN of the trial: the real TASK.md was not there)\nBoth sides start from the stock configuration.\n\n{a}{b}\n"
    print(f"   {task}: the real TASK.md is not there (or has no markers): A STAND-IN is used")
head, rest = text.split(a)
_, tail = rest.split(b)
block = "Where each side starts (a trial):\n" + "".join(f"- `{n}`: {row[s]['qps']:,.0f} / {row[s]['qps_unsynced']:,.0f}: its start (a trial).\n" for s, n in (("tc", "torch.compile"), ("vm", "torch.vm")))
open(f"{T}/TASK.md", "w").write(head + a + block + b + tail)
print(f"   {task}: the dry start rows:", {s: (round(row[s]["qps"]), round(row[s]["qps_unsynced"]), row[s].get("eligible"), row[s].get("sha")) for s in row})
PY
done
mkdir -p $HILL_PRIVATE/programs
for i in $(seq 1 124); do : > $HILL_PRIVATE/programs/q$i.py; done
: > $HILL_PRIVATE/run_programs.py; : > $HILL_PRIVATE/run_states.py

say "C  the preflight on the prepared dry tasks"
pre C
missing C 260

say "D  things broken one at a time (each must be MISSING in its task, and start.sh must refuse both)"
echo "-- D1 a file of llm/vm's tree changed after its start row"
echo 'x = 2' > $R/llm/vm/tree/torch/a.py; pre D1; missing D1; N=D1; start llm seq2seq; echo 'x = 1' > $R/llm/vm/tree/torch/a.py
echo "-- D2 a second official row in seq2seq/tc"
cp $R/seq2seq/tc/log.jsonl $R/tc_log.keep; cat $R/tc_log.keep >> $R/seq2seq/tc/log.jsonl; pre D2; missing D2; N=D2; start llm seq2seq; cp $R/tc_log.keep $R/seq2seq/tc/log.jsonl
echo "-- D3 a placeholder in llm/TASK.md"
cp $R/llm/TASK.md $R/TASK.keep; sed -i 's/^- `torch.vm`: /- `torch.vm`: 1 \/ 1 (PLACEHOLDER) was: /' $R/llm/TASK.md; pre D3; missing D3; cp $R/TASK.keep $R/llm/TASK.md
echo "-- D4 the private directory closed"
chmod 000 $HILL_PRIVATE; pre D4; missing D4; chmod 700 $HILL_PRIVATE
echo "-- D5 llm/tc's README with its table's place NOT WRITTEN YET (the real README as it is)"
cp $R/llm/tc/README.md $R/README.keep; cp $H/llm/tc/README.md $R/llm/tc/README.md; pre D5; missing D5; N=D5; start llm seq2seq; cp $R/README.keep $R/llm/tc/README.md
echo "-- D6 a start_state.txt in the stock task (seq2seq/vm)"
echo "state: something installed" > $R/seq2seq/vm/start_state.txt; pre D6; missing D6; mkdir -p $R/gone; mv $R/seq2seq/vm/start_state.txt $R/gone/
echo "-- D7 a module in the stock task's reusable/ (seq2seq/tc)"
echo "x = 1" > $R/seq2seq/tc/tree/reusable/copied.py; pre D7; missing D7; N=D7; start llm seq2seq; mv $R/seq2seq/tc/tree/reusable/copied.py $R/gone/
echo "-- D7a..c THE START STATE'S CHECKS (HILL_DRY_CHECKS=1: each dry side's start_checks.json is read as checkstart.sh --show reads the real one)"
export HILL_DRY_CHECKS=1
checks() { echo "{\"programs\": true, \"announced\": true, \"speed\": $2, \"private\": \"none\", \"private_programs\": true, \"when\": \"a trial\"}" > $R/$1/start_checks.json; }
for d in llm/tc llm/vm seq2seq/tc seq2seq/vm; do checks $d true; done
echo "-- D7a the speed check of a STOCK start state (seq2seq/vm) was not run (null): MISSING"
checks seq2seq/vm null; pre D7a; missing D7a 330; N=D7a; start llm seq2seq; checks seq2seq/vm true
echo "-- D7b the speed check of a start state that is a STATE (llm/tc) says no: MISSING (such a state is corrected or replaced)"
checks llm/tc false; pre D7b; missing D7b 330; N=D7b; start llm seq2seq; checks llm/tc true
echo "-- D7c the speed check of a STOCK start state (seq2seq/tc) says no: a NOTE, not MISSING (stock is the start by definition); it stays so for D8 and the start (E)"
checks seq2seq/tc false; pre D7c; missing D7c; grep -h "^NOTE" $R/preflight_D7c_*.txt | cut -c1-330
echo "-- D8 everything put back"
pre D8; missing D8

say "E  start.sh llm seq2seq"
bash $H/start.sh llm seq2seq > $R/start_E.txt 2>&1; echo "[start.sh llm seq2seq: exit $?]"; cat $R/start_E.txt | cut -c1-260
for t in $TASKS; do
  echo "$t: start_time $(cat $R/$t/start_time); tc/deadline $(cat $R/$t/tc/deadline); vm/deadline $(cat $R/$t/vm/deadline); deadline - start = $(( $(cat $R/$t/tc/deadline) - $(cat $R/$t/start_time) )) s"
done
echo "the private directory's mode: $(stat -c %a $HILL_PRIVATE); the two tasks' start_time are $([ "$(cat $R/llm/start_time)" = "$(cat $R/seq2seq/start_time)" ] && echo THE SAME || echo DIFFERENT)"
N=E2; start llm seq2seq
N=E3; start seq2seq
pre E; missing E 200 | head -4

say "F  what reads the start"
NOTE="The decode step is compiled once for the whole batch instead of once per call, which removes the per-call guard evaluation; measured 3 percent faster in a quick look."
for pair in "llm tc" "seq2seq vm"; do
  set -- $pair
  $H/measure $1 $2 --official "too short" > $R/measure_F1_$1.txt 2>&1; echo "[measure $1 $2 --official \"too short\": exit $?] $(grep -i -m1 'note' $R/measure_F1_$1.txt | cut -c1-200)"
  $H/measure $1 $2 --official "$NOTE" > $R/measure_F2_$1.txt 2>&1; echo "[measure $1 $2 --official with a note that explains: exit $?]"
  python3 -I - $R/$1 $2 <<'PY'
import json, sys
T, side = sys.argv[1:3]
start = float(open(f"{T}/start_time").read())
rows = [json.loads(l) for l in open(f"{T}/{side}/log.jsonl")]
print(f"   {side} rows: {len(rows)}; the new row: {rows[-1].get('kind')}, handed in {rows[-1]['handed_time'] - start:.1f} s behind the start, limits {rows[-1].get('limits')}")
PY
  echo $(( $(date +%s) - 5 )) > $R/$1/$2/deadline
  $H/measure $1 $2 --official "$NOTE" > $R/measure_F3_$1.txt 2>&1; echo "[measure $1 $2 --official behind the deadline: exit $?] $(grep -i -m1 'deadline' $R/measure_F3_$1.txt | cut -c1-200)"
done
python3 -I $H/tools/gpuq.py stop > /dev/null 2>&1
chmod 700 $HILL_PRIVATE
echo; echo "root $R (the dry queue's server was stopped)"
