#!/bin/bash
# apply_prior.sh TASK SIDE [--no-source] [--no-engine] [--no-tests] [--config FILE] [--note FILE]: puts a side's own
# final state of the fourth climb on this task (TASK/SIDE/prior/climb4) into its tree and config.py, for the second
# start row ("this side's final configuration of the fourth climb, on this build") and as the state the side
# starts from. Run by whoever prepares the experiment, after the first start row (the dashboard's configuration on
# the untouched tree), never after the start.
#   the modules of climb4/reusable/        -> tree/reusable/
#   climb4/source.patch (Python of torch)  -> applied to tree/ (--no-source: not; where the tree already has it)
#   vm: climb4/engine.patch                -> applied to tree/engine and the engine built (--no-engine: not)
#   vm: climb4/tests.patch                 -> applied to tree/test (--no-tests: not)
#   climb4/config.py (or --config FILE: the same configuration with the least change that makes it run on this
#   build) -> config.py
# A patch that does not apply as it is stops the script before anything of it is written: look, and use the switch
# or a changed copy. --note FILE: what was changed and why, put into prior/README.md ("What of it is in your tree
# at the start"); without it the section lists what this script applied.
set -e
H=/home/dev/local/hill5
TASK=$1; SIDE=$2; shift 2
case "$TASK" in yolov3|llm) ;; *) echo "apply_prior.sh TASK SIDE"; exit 2;; esac
case "$SIDE" in tc|vm) ;; *) echo "apply_prior.sh TASK SIDE"; exit 2;; esac
D=$H/$TASK/$SIDE; P=$D/prior/climb4; TREE=$D/tree
[ -e $H/$TASK/start_time ] && { echo "apply_prior: $TASK has started"; exit 1; }
SOURCE=1; ENGINE=1; TESTS=1; CONFIG=$P/config.py; NOTE=
while [ $# -gt 0 ]; do
  case "$1" in
    --no-source) SOURCE=0;; --no-engine) ENGINE=0;; --no-tests) TESTS=0;;
    --config) CONFIG=$2; shift;; --note) NOTE=$2; shift;;
    *) echo "apply_prior: unknown argument $1"; exit 2;;
  esac
  shift
done
applies() { # applies PATCHFILE: it has changes and they apply to the tree as it is
  grep -q "^diff --git" $1 || return 1
  patch -p1 --dry-run -s -f -d $TREE < $1 > $D/work/patch_check.out 2>&1 || { echo "apply_prior: $1 does not apply to $TREE as it is:"; head -20 $D/work/patch_check.out; exit 1; }
}
mkdir -p $D/work
DONE=""
for f in $P/reusable/*.py; do
  [ "$(basename $f)" = __init__.py ] && continue
  cp $f $TREE/reusable/
  DONE="$DONE\`tree/reusable/$(basename $f)\` "
done
SAID="- The modules of \`prior/climb4/reusable/\` are in your tree: $DONE"
if [ $SOURCE = 1 ] && applies $P/source.patch; then
  patch -p1 -s -f -d $TREE < $P/source.patch
  SAID="$SAID
- \`prior/climb4/source.patch\` is applied to your tree: $(grep '^diff --git' $P/source.patch | sed 's#.* b/##' | tr '\n' ' ')"
fi
if [ $SIDE = vm ]; then
  if [ $TESTS = 1 ] && applies $P/tests.patch; then
    patch -p1 -s -f -d $TREE < $P/tests.patch
    SAID="$SAID
- \`prior/climb4/tests.patch\` is applied to your tree: $(grep '^diff --git' $P/tests.patch | sed 's#.* b/##' | tr '\n' ' ')"
  fi
  if [ $ENGINE = 1 ] && applies $P/engine.patch; then
    patch -p1 -s -f -d $TREE < $P/engine.patch
    $D/build_rs.sh
    SAID="$SAID
- \`prior/climb4/engine.patch\` is applied to your tree's engine, and the engine is built from it: $(grep '^diff --git' $P/engine.patch | sed 's#.* b/##' | tr '\n' ' ')"
  fi
fi
cp $CONFIG $D/config.py
SAID="$SAID
- \`config.py\` is \`prior/climb4/config.py\`$([ $CONFIG = $P/config.py ] || echo ' with the changes named below'); \`start_config.py\` is the dashboard's configuration (the first start row)."
[ -n "$NOTE" ] && SAID="$SAID
$(cat $NOTE)"
python3 -I - "$D/prior/README.md" "$SAID" <<'PY'
import sys
path, said = sys.argv[1:3]
text = open(path).read()
head, rest = text.split("## What of it is in your tree at the start\n", 1)
tail = rest.split("\nThe journals of the earlier climbs", 1)[1]
intro = ("Your tree and `config.py` ARE your side's last state of the fourth climb on this task, on today's build: the second\n"
         "start row of TASK.md is its measurement, taken before the start by whoever prepared the experiment.\n")
open(path, "w").write(head + "## What of it is in your tree at the start\n\n" + intro + said + "\n\nThe journals of the earlier climbs" + tail)
PY
echo "apply_prior: $TASK $SIDE"; echo "$SAID"
