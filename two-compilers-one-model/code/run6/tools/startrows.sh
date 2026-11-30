#!/bin/bash
# startrows.sh TASK [--give-way SECONDS]: the start row of each side of TASK, before the start (it needs the GPU:
# about 5 to 10 minutes per row): the stock configuration (configs/TASK_SIDE_start.py) on the untouched tree and the
# model as it is written: the curve's origin, and where the side starts (the sixth climb is a restart). A row that
# is there is not measured again; then the survey of the start state (tools/survey.py) into TASK/SIDE/as_written.txt.
# Then tools/fill_start.py TASK writes the rows into TASK.md.
H=/home/dev/local/hill6
TASK=$1; shift
[ -n "$TASK" ] && grep -q "\"$TASK\"" $H/tasks.json || { echo "startrows.sh TASK [--give-way SECONDS]"; exit 2; }
[ -e $H/$TASK/start_time ] && { echo "startrows: $TASK has started"; exit 1; }
for side in tc vm; do
  D=$H/$TASK/$side
  N=$(grep -c '"kind": "official"' $D/log.jsonl 2>/dev/null); N=${N:-0}
  if [ "$N" = 0 ]; then
    cmp -s $D/config.py $D/start_config.py || { echo "startrows: $D/config.py is not the start configuration"; exit 1; }
    $H/measure $TASK $side --official "start: the stock configuration, the model as it is written" "$@" || exit 1
  fi
  # What the side's compiler has of the task as written, and why not the rest (tools/survey.py): for the side to read.
  [ -s $D/as_written.txt ] || $H/run $TASK $side --gpu python $H/tools/survey.py $TASK $side > $D/as_written.txt 2> $D/work/as_written.err
done
python3 -I $H/tools/fill_start.py $TASK
