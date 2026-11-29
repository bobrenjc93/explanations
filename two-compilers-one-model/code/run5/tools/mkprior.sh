#!/bin/bash
# mkprior.sh TASK: fills TASK/{tc,vm}/prior/ with each side's own earlier work.
#   climb1, climb2, climb3   the three first climbs (all on yolov3): the final configuration, the journal, the
#                            official rows and the source changes, as a patch against that climb's start.
#   climb4                   the side's own final state of the fourth climb ON THIS TASK: config.py (its last
#                            recorded state), journal.md, summary.md (its final message), rows.txt, reusable/ (the
#                            modules of its `reusable` package), and what it changed in its tree against its start
#                            (source.patch: the Python of torch; for vm also engine.patch and tests.patch).
#   climb4_OTHER             the same of the same side on the other task of the fourth climb.
# Reads the earlier experiments' directories and the summaries in summaries/ (taken from the fourth climb's
# transcripts by whoever prepared this experiment); writes only under hill5/TASK/SIDE/prior. A side gets only its
# own side's work.
set -e
H=/home/dev/local/hill5
TASK=${1:?mkprior.sh TASK}
L=/home/dev/local
rows() { # rows LOG UNIT: the official rows of a log, one line each
  python3 -I - "$1" "$2" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "official":
        print(f"{r.get('utc', '')[:16]}  {r.get('qps') or 0:7.0f} {sys.argv[2]}  counted {r.get('eligible')}  {r.get('note', '')}")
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
fourth() { # fourth TASK4 SIDE DEST: the side's final state of the fourth climb on TASK4
  local t=$1 side=$2 dest=$3 unit=images/s
  [ $t = llm ] && unit=tokens/s
  local src=$L/hill4/$t/$side
  local sha
  sha=$(last $src/log.jsonl)
  mkdir -p $dest/reusable
  git --no-optional-locks -C $src/tree show "$sha:hill_config.py" > $dest/config.py
  cp $src/journal.md $dest/journal.md
  cp $H/summaries/${t}_$side.md $dest/summary.md
  rows $src/log.jsonl $unit > $dest/rows.txt
  git --no-optional-locks -C $src/tree archive "$sha" reusable | tar -x -C $dest
  patch $src/tree $sha $dest/source.patch torch
  if [ $side = vm ]; then
    patch $src/tree $sha $dest/engine.patch engine rust
    patch $src/tree $sha $dest/tests.patch test
  fi
  echo "$sha" > $dest/snapshot.txt
}
OTHER=llm; [ $TASK = llm ] && OTHER=yolov3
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
  [ -e $P/climb4 ] || fourth $TASK $side $P/climb4
  [ -e $P/climb4_$OTHER ] || fourth $OTHER $side $P/climb4_$OTHER
  sed -e "s/TASKNAME/$TASK/g" -e "s/OTHERTASK/$OTHER/g" $H/docs/PRIOR_${side}_$TASK.md > $P/README.md
done
patch $L/hill2/tc/tree HEAD $H/$TASK/tc/prior/climb2/source.patch torch
patch $L/hill3/tc/tree HEAD $H/$TASK/tc/prior/climb3/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/source.patch torch
patch $L/hill2/vm/tree HEAD $H/$TASK/vm/prior/climb2/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/python.patch torch
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/engine.patch engine rust
patch $L/hill3/vm/tree HEAD $H/$TASK/vm/prior/climb3/tests.patch test
find $H/$TASK/tc/prior $H/$TASK/vm/prior -type f -printf '%s %p\n'
