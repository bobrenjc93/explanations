#!/bin/bash
# mkprior.sh TASK: fills TASK/{tc,vm}/prior/ with each side's own earlier work, for READING: nothing of it is put
# into a side's tree or config.py.
# Changed from hill6 (in hill7): the path, where the summaries are read from (HILL_SUMMARIES, default hill6's: they
# are not copied), and THE SIXTH CLIMB (climb6_yolov3, climb6_llm, climb6_generate, made as the fourth's and fifth's
# are, with summary.md from summaries/climb6 (written from the side's own journal, rows and verdicts: at most 60
# lines, nothing of the other side) and checks.txt (what the checks after the deadline said of each of the side's
# recorded states)).
# Changed from hill7 (in hill8): THE SEVENTH CLIMB is added (climb7_llm, climb7_generate: its one pair; its second
# pair, yolov3 and train, was cancelled), made as the sixth's are from hill7's directories. Two of its files may
# come LATER than the rest, because the seventh climb's checks and summaries were still being made when hill8 was:
#   checks.txt   from /home/dev/local/hill10/TASK/acc/out/verdicts.json WHEN THAT FILE IS THERE; else one line that
#                says "not checked yet"
#   summary.md   from hill8/summaries/climb7/TASK_SIDE.md when it is there (written by a reader that saw that side's
#                files only); else there is none
# and both are written again by every run, so `setup.sh prior TASK` fills them later (before TASK's start: a task
# that has started is not touched). The last lines say what is still missing.
#   climb1, climb2, climb3   the three first climbs (all on yolov3): the final configuration, the journal, the
#                            official rows and the source changes, as a patch against that climb's start.
#   climb4_yolov3, climb4_llm, climb5_yolov3, climb5_llm
#                            the side's own LAST recorded state of the fourth and of the fifth climb on each of
#                            their two tasks: config.py, journal.md, summary.md (its final message), rows.txt,
#                            reusable/ (the modules of its `reusable` package), and what it changed in its tree
#                            against that climb's start (source.patch: the Python of torch; for vm also
#                            engine.patch and tests.patch), snapshot.txt.
#   climb6_yolov3, climb6_llm, climb6_generate
#                            the same for the sixth climb (a restart from the models as written), and
#                            checks.txt.
#   climb7_llm, climb7_generate
#                            the same for the seventh climb (a restart too); rows.txt also has each row's hand-in time.
#   climb8_llm, climb8_generate
#                            the same for THE EIGHTH CLIMB (added in hill9; made from hill8's directories as the
#                            seventh's are from hill7's). It was not a restart: source.patch is what the eighth
#                            climb changed against ITS START ROW, so the directory also gets start_state.txt (what
#                            that side started from) and, where the start state brought changes of the compiler's
#                            source, start_source.patch (hill8's TASK/SIDE/start_source.patch). Its checks.txt and
#                            summary.md come late, as the seventh's did in hill8: from
#                            /home/dev/local/hill10/TASK/acc/out/verdicts.json and hill9/summaries/climb8/TASK_SIDE.md,
#                            written again by every run.
# Reads the earlier experiments' directories (hill, hill2, hill3, hill4, hill5, hill6, hill7, hill8: read only) and the
# summaries in $HILL_SUMMARIES/climb4, climb5 (the agents' final messages, taken from their transcripts by whoever
# prepared the experiment) and hill9/summaries/climb6, climb7, climb8; writes only under hill9/TASK/SIDE/prior. A side
# gets only its own side's work.
set -e
H=/home/dev/local/hill10
S=${HILL_SUMMARIES:-/home/dev/local/hill10/summaries}
TASK=${1:?mkprior.sh TASK}
L=/home/dev/local
[ -e $H/$TASK/start_time ] && { echo "mkprior: $TASK has started: its prior/ is not touched"; exit 1; }
rows() { # rows LOG UNIT: the official rows of a log, one line each (a row that has a hand-in time: that too)
  python3 -I - "$1" "$2" <<'PY'
import json, sys, time
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "official":
        both = f"{r.get('qps') or 0:7.0f}" + (f" / {r['qps_unsynced']:7.0f}" if r.get("qps_unsynced") else "")
        handed = f" (handed in {time.strftime('%H:%M', time.gmtime(r['handed_time']))})" if r.get("handed_time") else ""
        print(f"{r.get('utc', '')[:16]}{handed}  {both} {sys.argv[2]}  counted {r.get('eligible')}  {r.get('note', '')}")
PY
}
last() { # last LOG: the snapshot of the last official row of a log
  python3 -I - "$1" <<'PY'
import json, sys
sha = None
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "official" and r.get("sha"):
        sha = r["sha"]
print(sha)
PY
}
patch() { # patch TREE LAST OUT [PATHSPEC...]: what snapshot LAST changed against the tree's first, without binaries
  local tree=$1 last=$2 out=$3; shift 3
  local first
  first=$(git --no-optional-locks -C $tree rev-list --max-parents=0 $last | tail -1)
  git --no-optional-locks -C $tree diff $first $last -- "$@" ':(exclude)hill_config.py' ':(exclude)*.so' ':(exclude)*.lock' > $out
  [ -s $out ] || { echo "(nothing changed)" > $out; }
}
checks() { # checks VERDICTS SIDE: what the checks after the deadline said of each recorded state of SIDE (its own rows only)
  python3 -I - "$1" "$2" <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
rows = v["rows"][sys.argv[2]]
print("The checks after the deadline (the announced list of TASK.md) on each of your side's recorded states, in order.")
print("A start row that fails only a speed check (the speed afterwards, the speed on sizes it has not seen) is the stock")
print("configuration as it is: it compiles again there. Columns: UTC, throughput, the verdict and why, [the row's note].")
if v.get("complete") is False:
    print(f"NOT COMPLETE: some states were still being checked when this was written (the verdicts of {v.get('made_utc', '?')}).")
for r in rows:
    print(f"{r.get('utc', '')[:16]}  {r.get('qps') or 0:7.0f}  {(r.get('state') or '?'):8s} {r.get('why') or ''}  [{(r.get('note') or '')[:90]}]")
PY
}
state() { # state CLIMB TASK SIDE DEST: the side's last recorded state of climb CLIMB (4 to 8) on TASK
  local n=$1 t=$2 side=$3 dest=$4 unit=images/s
  [ $t = llm ] && unit=tokens/s
  [ $t = generate ] && unit="new tokens/s"
  local S=$S
  [ $n = 6 ] && S=$H/summaries
  local src=$L/hill$n/$t/$side
  local sha
  sha=$(last $src/log.jsonl)
  mkdir -p $dest/reusable
  git --no-optional-locks -C $src/tree show "$sha:hill_config.py" > $dest/config.py
  cp $src/journal.md $dest/journal.md
  # The sixth climb's journal of vm on yolov3 quotes, in two notes "for the record", the first words of the OTHER
  # side's measurement notes as a process listing showed them: those words are taken out of the copy (nothing else is).
  [ $n = 6 ] && python3 -I - $dest/journal.md <<'PY'
import os, sys
path = sys.argv[1]
text = open(path).read()
for words in ("('this side's fifth-climb final state put in as one step')", " (among them the tc side's 'lean CUDA-graph replay ...' on llm and 'one decode step a graph' on generate)"):
    text = text.replace(words, " (the words are left out of this copy)" if words.startswith("(") else "")
with open(path + ".new", "w") as f:
    f.write(text)
os.replace(path + ".new", path)
PY
  [ $n -ge 7 ] || cp $S/climb$n/${t}_$side.md $dest/summary.md   # the seventh's and the eighth's: late(), below
  rows $src/log.jsonl "$unit" > $dest/rows.txt
  [ $n = 6 ] && checks $L/hill$n/$t/acc/out/verdicts.json $side > $dest/checks.txt
  git --no-optional-locks -C $src/tree archive "$sha" reusable | tar -x -C $dest
  patch $src/tree $sha $dest/source.patch torch
  if [ $side = vm ]; then
    patch $src/tree $sha $dest/engine.patch engine rust
    patch $src/tree $sha $dest/tests.patch test
  fi
  echo "$sha" > $dest/snapshot.txt
  # A climb that was not a restart (the eighth): what its start state was, and the source changes that state brought.
  [ -s $src/start_state.txt ] && cp $src/start_state.txt $dest/start_state.txt
  [ -s $src/start_source.patch ] && cp $src/start_source.patch $dest/start_source.patch
  return 0
}
MISSING=()
late() { # late CLIMB TASK SIDE DEST: the two files of the seventh (the eighth) climb that may come after the rest: written again by every run
  local n=$1 t=$2 side=$3 dest=$4 said
  local v=$L/hill$n/$t/acc/out/verdicts.json s=$H/summaries/climb$n/${t}_$side.md
  if [ -s $v ] && said=$(checks $v $side 2> /dev/null); then
    printf '%s\n' "$said" > $dest/checks.txt
    case "$said" in *"NOT COMPLETE"*) MISSING+=("$side/prior/climb${n}_$t/checks.txt: the checks of climb $n on $t are not complete");; esac
  else
    echo "not checked yet: the checks after the deadline had not delivered their verdicts on that climb's states of task $t when this directory was made." > $dest/checks.txt
    [ -s $v ] && MISSING+=("$side/prior/climb${n}_$t/checks.txt: not checked yet ($v is there but could not be read for side $side)") \
              || MISSING+=("$side/prior/climb${n}_$t/checks.txt: not checked yet ($v is not there)")
  fi
  if [ -s $s ]; then
    cp $s $dest/summary.md.new && mv $dest/summary.md.new $dest/summary.md
  else
    MISSING+=("$side/prior/climb${n}_$t/summary.md: none ($s is not there)")
  fi
  return 0
}
for side in tc vm; do
  P=$H/$TASK/$side/prior
  mkdir -p $P/climb1 $P/climb2 $P/climb3
  for n in 1 2 3; do
    src=$L/hill; [ $n = 2 ] && src=$L/hill2; [ $n = 3 ] && src=$L/hill3
    cp $src/$side/config.py $P/climb$n/config.py
    cp $src/$side/journal.md $P/climb$n/journal.md
    rows $src/$side/log.jsonl images/s > $P/climb$n/rows.txt
  done
  cp $L/hill/$side/final.patch $P/climb1/source.patch
  cp $L/hill2/$side/summary.md $P/climb2/summary.md
  for n in 4 5; do
    for t in yolov3 llm; do
      [ -e $P/climb${n}_$t ] || state $n $t $side $P/climb${n}_$t
    done
  done
  for t in yolov3 llm generate; do
    [ -e $P/climb6_$t ] || state 6 $t $side $P/climb6_$t
  done
  for n in 7 8; do   # the seventh and the eighth climb: one pair each
    for t in llm generate; do   # made aside and moved, so that a run that failed leaves no half of it
      if [ ! -e $P/climb${n}_$t ]; then
        state $n $t $side $P/climb${n}_$t.new
        mv $P/climb${n}_$t.new $P/climb${n}_$t
      fi
      late $n $t $side $P/climb${n}_$t
    done
  done
  # (9c) sound_state/: torch.compile's best eighth-climb state on this task WITHOUT the compiler-level pieces that fail
  # the programs check (work_setup/start9/TASK_tc: made and tried on the CPU by whoever prepared the ninth climb).
  # For reading and reuse, NOT installed: the ninth climb is a restart. Made once (remove it to have it made again).
  S9=$H/work_setup/start9/${TASK}_tc
  if [ $side = tc ] && [ -s $S9/README.md ] && [ ! -e $P/sound_state ]; then
    mkdir -p $P/sound_state.new
    cp $S9/config.py $S9/README.md $P/sound_state.new/
    cp -r $S9/reusable $P/sound_state.new/reusable
    [ -s $S9/source.patch ] && cp $S9/source.patch $P/sound_state.new/source.patch
    mv $P/sound_state.new $P/sound_state
  fi
  sed -e "s/TASKNAME/$TASK/g" $H/docs/PRIOR_$side.md > $P/README.md
  # the line TASK_NOTES of a template (PRIOR_vm.md, under the eighth climb's numbers): docs/NOTES_TASK_SIDE.md where there is one
  # (what the side's start state leaves open on this task, from whoever built it), else nothing
  python3 -I - $P/README.md $H/docs/NOTES_${TASK}_$side.md <<'PYEOF'
import os, sys
path, notes = sys.argv[1:3]
text = open(path).read()
if "TASK_NOTES\n" in text:
    with open(path, "w") as f:
        f.write(text.replace("TASK_NOTES\n", open(notes).read().rstrip("\n") + "\n" if os.path.exists(notes) else ""))
PYEOF
  grep -q "EIGHTH_CLIMB_NUMBERS" $P/README.md && MISSING+=("$side/prior/README.md: the line EIGHTH_CLIMB_NUMBERS of docs/PRIOR_$side.md is not filled")
done
patch $L/hill2/tc/tree HEAD $H/$TASK/tc/prior/climb2/source.patch torch
patch $L/hill3/tc/tree HEAD $H/$TASK/tc/prior/climb3/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/python.patch torch
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/tests.patch test
find $H/$TASK/tc/prior $H/$TASK/vm/prior -type f | wc -l
if [ ${#MISSING[@]} -gt 0 ]; then
  echo "mkprior: $TASK: STILL TO COME (then \`$H/setup.sh prior $TASK\` again; start.sh refuses the task until then):"
  for m in "${MISSING[@]}"; do echo "  $TASK/$m"; done
fi
exit 0
