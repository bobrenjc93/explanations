#!/bin/bash
# startrows.sh TASK: what TASK needs from the GPU before its start: the task's eager reference (TASK/eager.json),
# the start row of each side (the stock configuration, configs/TASK_SIDE_start.py, on the untouched tree and the model
# as it is written: the curve's origin), and the survey of the start state (tools/survey.py) into
# TASK/SIDE/as_written.txt. What is there is not taken again. Then tools/fill_start.py TASK writes the rows into TASK.md.
# Changed from hill6: the eager reference comes first (rows carry it); the survey is an untimed job of the queue
# (600 s: before the start the 300 s cap of a side's own job does not hold); no --give-way (the queue gives way).
# Take the start rows of EVERY task before the first start.sh: while a task climbs, the short limits hold (measure.py).
H=<the experiment>
TASK=$1; shift
[ -n "$TASK" ] && grep -q "\"$TASK\"" $H/tasks.json || { echo "startrows.sh TASK"; exit 2; }
[ -e $H/$TASK/start_time ] && { echo "startrows: $TASK has started"; exit 1; }
[ -s $H/$TASK/eager.json ] || $H/measure $TASK eager || exit 1
for side in tc vm; do
  D=$H/$TASK/$side
  N=$(grep -c '"kind": "official"' $D/log.jsonl 2>/dev/null); N=${N:-0}
  if [ "$N" = 0 ]; then
    cmp -s $D/config.py $D/start_config.py || { echo "startrows: $D/config.py is not the start configuration"; exit 1; }
    $H/measure $TASK $side --official "start: the stock configuration, the model as it is written" || exit 1
  fi
  # What the side's compiler has of the task as written, and why not the rest (tools/survey.py): for the side to read.
  [ -s $D/as_written.txt ] || HILL_LIMIT_MAX=600 $H/run $TASK $side --gpu --untimed --limit 600 python $H/tools/survey.py $TASK $side > $D/as_written.txt 2> $D/work/as_written.err
done
python3 -I $H/tools/fill_start.py $TASK
