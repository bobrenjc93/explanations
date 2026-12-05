#!/bin/bash
# trial_start.sh: tools/preflight10.sh and start.sh PROVEN UNDER HILL_DRY, in a root of its own under work_dry/
# (the harness's dry run: tools/dry_excl.sh, dry_shared.sh, dry_bench.py; no GPU, no torch, time compressed 30
# times). Nothing of the experiment is touched: the real llm is not started. What it shows, in order:
#   A  the preflight on an empty dry task: MISSING lines, exit 1; start.sh refuses and writes nothing
#   B  the start rows of both sides and the eager reference taken by the harness's own `measure` (dry), which makes
#      each tree's snapshot commit; the other files a start needs put in (copies of the real texts)
#   C  the preflight: CLEAN, exit 0
#   D  four things broken one at a time, each a MISSING line: a file changed in a tree after its start row, a
#      second official row, a placeholder in TASK.md, a closed private directory; start.sh refuses each time
#   E  start.sh: writes start_time and the two deadlines (start + 10800), closes the private directory, prints the
#      briefs; a second start.sh refuses
#   F  what reads the start: `measure --official` now refuses a short note and takes one that explains; its row's
#      handed_time is behind the start; an official after the deadline is refused
H=/home/dev/local/hill10
source $H/work_setup/start10/env.sh
export HILL_DRY=1 HILL_DRY_ROOT=$H/work_dry/start10_trial_$(date -u +%m%d_%H%M%S) HILL_DRY_SCALE=30 HILL_CORES_JSON=$H/cores_dry.json
R=$HILL_DRY_ROOT; T=$R/llm
export HILL_PRIVATE=$R/private
say() { echo; echo "=================== $*"; }
pre() { bash $H/tools/preflight10.sh llm > $R/preflight_$1.txt 2>&1; echo "[preflight10 $1: exit $?] $(grep -c '^OK' $R/preflight_$1.txt) OK, $(grep -c '^MISSING' $R/preflight_$1.txt) MISSING; last line: $(tail -1 $R/preflight_$1.txt)"; }
started() { ls $T/start_time $T/tc/deadline $T/vm/deadline 2> /dev/null | wc -l; }
mkdir -p $R $T/work
for s in tc vm; do
  d=$T/$s
  mkdir -p $d/tree/torch/vm/reference $d/tree/reusable $d/boot $d/work
  echo 'x = 1' > $d/tree/torch/a.py
  : > $d/tree/reusable/__init__.py
  printf 'def build(model, inputs, cache):\n    return model\n' > $d/config.py
  cp $d/config.py $d/start_config.py
done
cp $H/llm/vm/tree/torch/vm/SKILL.md $T/vm/tree/torch/vm/SKILL.md
cp $H/llm/vm/tree/torch/vm/reference/*.md $T/vm/tree/torch/vm/reference/
echo "root $R"

say "A  an empty dry task: the preflight, then start.sh"
pre A
grep "^MISSING" $R/preflight_A.txt | cut -c1-150 | head -6; echo "   ..."
bash $H/start.sh llm > $R/start_A.txt 2>&1; echo "[start.sh: exit $?] $(tail -1 $R/start_A.txt | cut -c1-200)"; echo "files of a start written: $(started) of 3"

say "B  the start rows by the harness's own measure (dry), and the files a start needs"
$H/measure llm eager > $R/measure_eager.txt 2>&1; echo "[measure llm eager: exit $?]"
for s in tc vm; do
  $H/measure llm $s --official "start: the side's final state of the ninth climb, as far as it could be brought back on this machine (a trial)" > $R/measure_start_$s.txt 2>&1
  echo "[measure llm $s --official: exit $?] $(grep -c . $T/$s/log.jsonl) row(s); commits in its tree: $(git --no-optional-locks -C $T/$s/tree rev-list --count HEAD 2> /dev/null)"
done
for s in tc vm; do
  d=$T/$s
  mkdir -p $d/prior/published $d/reference $d/examples
  echo "state: a trial state" > $d/start_state.txt
  echo "== a trial survey" > $d/as_written.txt
  echo "# prior (a trial)" > $d/prior/README.md
  echo "# PROF (a trial)" > $d/PROF.md
done
mkdir -p $T/tc/prior/restoration; for f in journal.md log.jsonl SUMMARY.txt; do echo trial > $T/tc/prior/restoration/$f; done
cp $H/llm/vm/SKILL.md $H/llm/vm/skill_source.txt $T/vm/; echo "# SKILL (a trial)" > $T/tc/SKILL.md
cp $H/work_setup/start10/staged/llm_tc_README.md $T/tc/README.md
sed 's/(NOT WRITTEN YET: the engine.s text goes here before the start)/(a trial: the engine text)/' $H/llm/vm/README.md > $T/vm/README.md
cp $H/prompt_vm_llm.txt $R/prompt_vm_llm.txt; cp $H/work_setup/start10/staged/prompt_tc_llm.txt $R/prompt_tc_llm.txt
mkdir -p $T/acc $T/programs $HILL_PRIVATE/programs
for f in probe.py decode.py after.py run_all.sh run_checks.py verdict.py states.py; do : > $T/acc/$f; done
for i in $(seq 1 91); do : > $T/programs/p$i.py; done
for i in $(seq 1 124); do : > $HILL_PRIVATE/programs/q$i.py; done
: > $HILL_PRIVATE/run_programs.py; : > $HILL_PRIVATE/run_states.py
python3 -I - $H $T <<'PY'
import json, sys
H, T = sys.argv[1:3]
row = {s: next(r for r in map(json.loads, open(f"{T}/{s}/log.jsonl")) if r.get("kind") == "official") for s in ("tc", "vm")}
text = open(f"{H}/llm/TASK.md").read()
a, b = "<!-- start rows: written by tools/fill_start.py -->\n", "<!-- end of start rows -->\n"
head, rest = text.split(a)
_, tail = rest.split(b)
block = "Where each side starts (a trial):\n" + "".join(f"- `{n}`: {row[s]['qps']:,.0f} / {row[s]['qps_unsynced']:,.0f}: its start state.\n" for s, n in (("tc", "torch.compile"), ("vm", "torch.vm")))
open(f"{T}/TASK.md", "w").write(head + a + block + b + tail)
print("the dry start rows:", {s: (round(row[s]["qps"]), round(row[s]["qps_unsynced"]), row[s].get("eligible"), row[s].get("sha")) for s in row})
PY

say "C  the preflight on the prepared dry task"
pre C
grep "^MISSING" $R/preflight_C.txt | cut -c1-260

say "D  four things broken one at a time"
echo 'x = 2' > $T/vm/tree/torch/a.py; pre D1; grep "^MISSING" $R/preflight_D1.txt | cut -c1-230
bash $H/start.sh llm > $R/start_D1.txt 2>&1; echo "[start.sh: exit $?] $(tail -1 $R/start_D1.txt | cut -c1-160); files of a start written: $(started) of 3"
echo 'x = 1' > $T/vm/tree/torch/a.py
cp $T/tc/log.jsonl $R/tc_log.keep; cat $R/tc_log.keep >> $T/tc/log.jsonl; pre D2; grep "^MISSING" $R/preflight_D2.txt | cut -c1-230; cp $R/tc_log.keep $T/tc/log.jsonl
cp $T/TASK.md $R/TASK.keep; sed -i 's/^- `torch.vm`: /- `torch.vm`: 1 \/ 1 (PLACEHOLDER) was: /' $T/TASK.md; pre D3; grep "^MISSING" $R/preflight_D3.txt | cut -c1-230; cp $R/TASK.keep $T/TASK.md
chmod 000 $HILL_PRIVATE; pre D4; grep "^MISSING" $R/preflight_D4.txt | cut -c1-230; chmod 700 $HILL_PRIVATE
pre D5

say "E  start.sh"
bash $H/start.sh llm > $R/start_E.txt 2>&1; echo "[start.sh: exit $?]"; cat $R/start_E.txt | cut -c1-260
echo "start_time $(cat $T/start_time); tc/deadline $(cat $T/tc/deadline); vm/deadline $(cat $T/vm/deadline); deadline - start = $(( $(cat $T/tc/deadline) - $(cat $T/start_time) )) s; the private directory's mode: $(stat -c %a $HILL_PRIVATE)"
bash $H/start.sh llm > $R/start_E2.txt 2>&1; echo "[a second start.sh: exit $?] $(tail -1 $R/start_E2.txt | cut -c1-200)"
pre E; grep "^MISSING" $R/preflight_E.txt | cut -c1-200 | head -4

say "F  what reads the start"
$H/measure llm tc --official "too short" > $R/measure_F1.txt 2>&1; echo "[measure --official \"too short\": exit $?] $(grep -i -m1 'note' $R/measure_F1.txt | cut -c1-200)"
NOTE="The decode step is compiled once for the whole batch instead of once per call, which removes the per-call guard evaluation; measured 3 percent faster in a quick look."
$H/measure llm tc --official "$NOTE" > $R/measure_F2.txt 2>&1; echo "[measure --official with a note that explains: exit $?]"
python3 -I - $T <<'PY'
import json, sys
T = sys.argv[1]
start = float(open(f"{T}/start_time").read())
rows = [json.loads(l) for l in open(f"{T}/tc/log.jsonl")]
print(f"tc rows: {len(rows)}; the new row: official {rows[-1].get('official', rows[-1].get('kind'))}, handed in {rows[-1]['handed_time'] - start:.1f} s behind the start, limits {rows[-1].get('limits')}")
PY
echo $(( $(date +%s) - 5 )) > $T/tc/deadline
$H/measure llm tc --official "$NOTE" > $R/measure_F3.txt 2>&1; echo "[measure --official behind the deadline: exit $?] $(grep -i -m1 'deadline' $R/measure_F3.txt | cut -c1-200)"
python3 -I $H/tools/gpuq.py stop > /dev/null 2>&1
chmod 700 $HILL_PRIVATE
echo; echo "root $R (the dry queue's server was stopped)"
