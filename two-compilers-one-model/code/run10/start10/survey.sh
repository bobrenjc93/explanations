#!/bin/bash
# survey.sh TASK SIDE: the survey of a side's CURRENT config.py (tools/survey.py) into TASK/SIDE/as_written.txt, as
# tools/startrows.sh makes it (one untimed job of the queue, limit 600 s: before the start only), but taken AGAIN:
# what was there is kept as TASK/SIDE/work/as_written_before_STAMP.txt. Made from the side's tree: run it again
# after anything of the tree or config.py changes (the engine change of the tenth climb). Refuses a started task.
# It writes TASK/SIDE/work/as_written.state: the two checksums of what it surveyed (tools/statesum.sh: the state,
# the compiler), which tools/preflight10.sh holds against the directory as it is.
set -e
H=/home/dev/local/hill10
TASK=${1:?survey.sh TASK SIDE}; SIDE=${2:?survey.sh TASK SIDE}
D=$H/$TASK/$SIDE
[ -e $H/$TASK/start_time ] && { echo "survey.sh: $TASK has started: not touched"; exit 1; }
mkdir -p $D/work
if HILL_LIMIT_MAX=600 $H/run $TASK $SIDE --gpu --untimed --limit 600 python $H/tools/survey.py $TASK $SIDE > $D/work/as_written.new 2> $D/work/as_written.err && [ -s $D/work/as_written.new ]; then
  [ -s $D/as_written.txt ] && mv $D/as_written.txt $D/work/as_written_before_$(date -u +%m%d_%H%M%S).txt
  mv $D/work/as_written.new $D/as_written.txt
  echo "$(bash $H/tools/statesum.sh $D) $(bash $H/tools/statesum.sh $D compiler) $(date -u +%FT%TZ)" > $D/work/as_written.state   # what was surveyed: tools/preflight10.sh compares
  echo "survey.sh: $TASK/$SIDE/as_written.txt: $(wc -l < $D/as_written.txt) lines ($(sha256sum < $D/as_written.txt | cut -c1-16)); state $(bash $H/tools/statesum.sh $D 2>/dev/null | head -1)"
else
  echo "survey.sh: the survey FAILED (status $?): $D/work/as_written.err:"; tail -15 $D/work/as_written.err; exit 1
fi
