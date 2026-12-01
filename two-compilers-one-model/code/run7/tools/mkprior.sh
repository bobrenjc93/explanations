#!/bin/bash
# mkprior.sh TASK: fills TASK/{tc,vm}/prior/ with each side's own earlier work, for READING: nothing of it is put
# into a side's tree or config.py.
# Changed from hill6: the path, where the summaries are read from (HILL_SUMMARIES, default hill6's: they are not
# copied), and THE SIXTH CLIMB is added (1 Dec, when its states were checked): climb6_yolov3, climb6_llm,
# climb6_generate, made as the fourth's and fifth's are, with summary.md from hill7/summaries/climb6 (written from
# the side's own journal, rows and verdicts: at most 60 lines, nothing of the other side) and checks.txt (what the
# checks after the deadline said of each of the side's recorded states).
#   climb1, climb2, climb3   the three first climbs (all on yolov3): the final configuration, the journal, the
#                            official rows and the source changes, as a patch against that climb's start.
#   climb4_yolov3, climb4_llm, climb5_yolov3, climb5_llm
#                            the side's own LAST recorded state of the fourth and of the fifth climb on each of
#                            their two tasks: config.py, journal.md, summary.md (its final message), rows.txt,
#                            reusable/ (the modules of its `reusable` package), and what it changed in its tree
#                            against that climb's start (source.patch: the Python of torch; for vm also
#                            engine.patch and tests.patch), snapshot.txt.
#   climb6_yolov3, climb6_llm, climb6_generate
#                            the same for the sixth climb (a restart from the models as written, as this one), and
#                            checks.txt.
# Reads the earlier experiments' directories (hill, hill2, hill3, hill4, hill5, hill6: read only) and the summaries
# in $HILL_SUMMARIES/climb4, climb5 (the agents' final messages, taken from their transcripts by whoever prepared
# the experiment) and hill7/summaries/climb6; writes only under hill7/TASK/SIDE/prior. A side gets only its own
# side's work.
set -e
H=<the experiment>
S=${HILL_SUMMARIES:-<the experiment>/summaries}
TASK=${1:?mkprior.sh TASK}
L=/home/dev/local
rows() { # rows LOG UNIT: the official rows of a log, one line each
  python3 -I - "$1" "$2" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "official":
        both = f"{r.get('qps') or 0:7.0f}" + (f" / {r['qps_unsynced']:7.0f}" if r.get("qps_unsynced") else "")
        print(f"{r.get('utc', '')[:16]}  {both} {sys.argv[2]}  counted {r.get('eligible')}  {r.get('note', '')}")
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
print("The checks after the deadline (the announced list of TASK.md) on each of your side's recorded states, in order.")
print("A start row that fails only a speed check (the speed afterwards, the speed on sizes it has not seen) is the stock")
print("configuration as it is: it compiles again there. Columns: UTC, throughput, the verdict and why, [the row's note].")
for r in v["rows"][sys.argv[2]]:
    print(f"{r.get('utc', '')[:16]}  {r.get('qps') or 0:7.0f}  {(r.get('state') or '?'):8s} {r.get('why') or ''}  [{(r.get('note') or '')[:90]}]")
PY
}
state() { # state CLIMB TASK SIDE DEST: the side's last recorded state of climb CLIMB (4, 5 or 6) on TASK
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
  cp $S/climb$n/${t}_$side.md $dest/summary.md
  rows $src/log.jsonl "$unit" > $dest/rows.txt
  [ $n = 6 ] && checks $L/hill$n/$t/acc/out/verdicts.json $side > $dest/checks.txt
  git --no-optional-locks -C $src/tree archive "$sha" reusable | tar -x -C $dest
  patch $src/tree $sha $dest/source.patch torch
  if [ $side = vm ]; then
    patch $src/tree $sha $dest/engine.patch engine rust
    patch $src/tree $sha $dest/tests.patch test
  fi
  echo "$sha" > $dest/snapshot.txt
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
  sed -e "s/TASKNAME/$TASK/g" $H/docs/PRIOR_$side.md > $P/README.md
done
patch $L/hill2/tc/tree HEAD $H/$TASK/tc/prior/climb2/source.patch torch
patch $L/hill3/tc/tree HEAD $H/$TASK/tc/prior/climb3/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/python.patch torch
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/tests.patch test
find $H/$TASK/tc/prior $H/$TASK/vm/prior -type f | wc -l
