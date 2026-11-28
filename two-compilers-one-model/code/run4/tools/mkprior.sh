#!/bin/bash
# mkprior.sh TASK: fills TASK/{tc,vm}/prior/ with each side's own earlier work: the final configuration, the
# journal, the official rows and the source changes (as a patch against that climb's start) of the three earlier
# climbs on yolov3. Reads the earlier experiments' directories; writes only under hill4/TASK/SIDE/prior.
set -e
H=/home/dev/local/hill4
TASK=${1:?mkprior.sh TASK}
L=/home/dev/local
rows() { # rows LOG: the official rows of a log, one line each
  python3 -I - "$1" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "official":
        print(f"{r.get('utc', '')[:16]}  {r.get('qps') or 0:7.0f} images/s  counted {r.get('eligible')}  {r.get('note', '')}")
PY
}
patch() { # patch TREE OUT [PATHSPEC...]: what the tree's last snapshot changed against its first, without binaries
  local tree=$1 out=$2; shift 2
  local first
  first=$(git --no-optional-locks -C $tree rev-list --max-parents=0 HEAD | tail -1)
  git --no-optional-locks -C $tree diff $first HEAD -- "$@" ':(exclude)hill_config.py' ':(exclude)*.so' ':(exclude)*.lock' > $out
}
for side in tc vm; do
  P=$H/$TASK/$side/prior
  mkdir -p $P/climb1 $P/climb2 $P/climb3
  for n in 1 2 3; do
    src=$L/hill; [ $n = 2 ] && src=$L/hill2; [ $n = 3 ] && src=$L/hill3
    cp $src/$side/config.py $P/climb$n/config.py
    cp $src/$side/journal.md $P/climb$n/journal.md
    rows $src/$side/log.jsonl > $P/climb$n/rows.txt
  done
  cp $L/hill/$side/final.patch $P/climb1/source.patch
  cp $L/hill2/$side/summary.md $P/climb2/summary.md
done
patch $L/hill2/tc/tree $H/$TASK/tc/prior/climb2/source.patch torch
patch $L/hill3/tc/tree $H/$TASK/tc/prior/climb3/source.patch torch
patch $L/hill2/vm/tree $H/$TASK/vm/prior/climb2/source.patch torch
patch $L/hill2/vm/tree $H/$TASK/vm/prior/climb2/engine.patch engine rust
patch $L/hill3/vm/tree $H/$TASK/vm/prior/climb3/python.patch torch
patch $L/hill3/vm/tree $H/$TASK/vm/prior/climb3/engine.patch engine rust
patch $L/hill3/vm/tree $H/$TASK/vm/prior/climb3/tests.patch test
find $H/$TASK/tc/prior $H/$TASK/vm/prior -type f -printf '%s %p\n'
