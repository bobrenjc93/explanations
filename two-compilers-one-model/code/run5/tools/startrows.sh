#!/bin/bash
# startrows.sh TASK [--give-way SECONDS]: the two start rows of each side of TASK, before the start (it needs the
# GPU: about 5 minutes per row). Per side: (1) the dashboard's configuration on the untouched tree (the curve's
# origin), (2) tools/apply_prior.sh (the side's own final state of the fourth climb into its tree and config.py;
# its arguments for this build, if any, are the words of docs/prior_args_TASK_SIDE) and the row "this side's final
# configuration of the fourth climb, on this build". A row that is there is not measured again. Then
# tools/fill_start.py TASK writes the rows into TASK.md.
H=/home/dev/local/hill5
TASK=$1; shift
case "$TASK" in yolov3|llm) ;; *) echo "startrows.sh TASK [--give-way SECONDS]"; exit 2;; esac
[ -e $H/$TASK/start_time ] && { echo "startrows: $TASK has started"; exit 1; }
for side in tc vm; do
  D=$H/$TASK/$side
  N=$(grep -c '"kind": "official"' $D/log.jsonl 2>/dev/null); N=${N:-0}
  if [ "$N" = 0 ]; then
    cmp -s $D/config.py $D/start_config.py || { echo "startrows: $D/config.py is not the start configuration"; exit 1; }
    $H/measure $TASK $side --official "start: the dashboard's configuration" "$@" || exit 1
    N=1
  fi
  if [ "$N" = 1 ]; then
    bash $H/tools/apply_prior.sh $TASK $side $(cat $H/docs/prior_args_${TASK}_$side 2>/dev/null) || exit 1
    $H/measure $TASK $side --official "start: this side's final configuration of the fourth climb, on this build" "$@" || exit 1
  fi
done
python3 -I $H/tools/fill_start.py $TASK
