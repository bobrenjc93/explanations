#!/bin/bash
# mkprior.sh TASK: fills TASK/{tc,vm}/prior/ with each side's own earlier work, for READING: the sixth climb is a
# restart, nothing of it is put into a side's tree or config.py.
#   climb1, climb2, climb3   the three first climbs (all on yolov3): the final configuration, the journal, the
#                            official rows and the source changes, as a patch against that climb's start.
#   climb4_yolov3, climb4_llm, climb5_yolov3, climb5_llm
#                            the side's own LAST recorded state of the fourth and of the fifth climb on each of
#                            their two tasks: config.py, journal.md, summary.md (its final message), rows.txt,
#                            reusable/ (the modules of its `reusable` package), and what it changed in its tree
#                            against that climb's start (source.patch: the Python of torch; for vm also
#                            engine.patch and tests.patch), snapshot.txt.
# Reads the earlier experiments' directories (hill, hill2, hill3, hill4, hill5: read only) and the summaries in
# summaries/climb4, summaries/climb5 (the agents' final messages, taken from their transcripts by whoever prepared
# this experiment); writes only under hill6/TASK/SIDE/prior. A side gets only its own side's work.
set -e
H=/home/dev/local/hill6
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
state() { # state CLIMB TASK SIDE DEST: the side's last recorded state of climb CLIMB (4 or 5) on TASK
  local n=$1 t=$2 side=$3 dest=$4 unit=images/s
  [ $t = llm ] && unit=tokens/s
  local src=$L/hill$n/$t/$side
  local sha
  sha=$(last $src/log.jsonl)
  mkdir -p $dest/reusable
  git --no-optional-locks -C $src/tree show "$sha:hill_config.py" > $dest/config.py
  cp $src/journal.md $dest/journal.md
  cp $H/summaries/climb$n/${t}_$side.md $dest/summary.md
  rows $src/log.jsonl $unit > $dest/rows.txt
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
