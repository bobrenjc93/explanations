#!/bin/bash
# startrows.sh TASK: what TASK needs from the GPU before its start: the task's eager reference (TASK/eager.json),
# the start row of each side (the measurement of its START STATE: the curve's origin), and the survey of the start
# state (tools/survey.py) into TASK/SIDE/as_written.txt. What is there is not taken again. Then tools/fill_start.py
# TASK writes the rows into TASK.md.
# Changed from hill7 (the eighth climb is not a restart): a side's start state is what tools/putstart.sh installed
# (TASK/SIDE/start_state.txt: its best earlier state), and its row is taken ONLY when that state passed its checks:
# TASK/SIDE/start_checks.json (tools/checkstart.sh) says true for the programs check (both parts), the announced
# checks, the speed check and the private probes, for the state AND THE COMPILER as they are now (hill9). A side without start_state.txt is on the stock configuration
# (configs/TASK_SIDE_start.py, the untouched tree, the model as it is written) and is not asked. Both sides are
# looked at before anything is measured. HILL_START_UNCHECKED=1 takes the rows all the same, and says so loudly.
# The row's note is "start: the side's best earlier state (WHICH)", or as before for the stock configuration.
# Changed from hill6: the eager reference comes first (rows carry it); the survey is an untimed job of the queue
# (600 s: before the start the 300 s cap of a side's own job does not hold); no --give-way (the queue gives way).
# Take the start rows of EVERY task before the first start.sh: while a task climbs, the short limits hold (measure.py).
H=/home/dev/local/hill10
TASK=$1; shift
[ -n "$TASK" ] && grep -q "\"$TASK\"" $H/tasks.json || { echo "startrows.sh TASK"; exit 2; }
[ -e $H/$TASK/start_time ] && { echo "startrows: $TASK has started"; exit 1; }
for side in tc vm; do   # the checks of each side's start state, before anything is measured
  D=$H/$TASK/$side
  N=$(grep -c '"kind": "official"' $D/log.jsonl 2>/dev/null); N=${N:-0}
  [ "$N" = 0 ] && [ -s $D/start_state.txt ] || continue
  if ! SAID=$(bash $H/tools/checkstart.sh $TASK $side --show 2>&1 | tail -1) || ! echo "$SAID" | grep -q "^PASSED"; then
    echo "startrows: $TASK $side: its start state ($(sed -n '1s/^state: //p' $D/start_state.txt)) is $SAID"
    if [ -n "$HILL_START_UNCHECKED" ]; then
      echo "startrows: !!!!! HILL_START_UNCHECKED: THE START ROW OF $TASK $side IS TAKEN ON A STATE THAT HAS NOT PASSED ITS CHECKS; TASK.md WILL SAY SO !!!!!"
    else
      echo "startrows: nothing measured. A start state that fails is corrected or replaced (tools/putstart.sh), then checked again (tools/checkstart.sh $TASK $side, and --private yes|no)."; exit 1
    fi
  fi
done
[ -s $H/$TASK/eager.json ] || $H/measure $TASK eager || exit 1
for side in tc vm; do
  D=$H/$TASK/$side
  N=$(grep -c '"kind": "official"' $D/log.jsonl 2>/dev/null); N=${N:-0}
  if [ "$N" = 0 ]; then
    cmp -s $D/config.py $D/start_config.py || { echo "startrows: $D/config.py is not the start configuration"; exit 1; }
    NOTE="start: the stock configuration, the model as it is written"
    [ -s $D/start_state.txt ] && NOTE="start: the side's best earlier state ($(sed -n '1s/^state: //p' $D/start_state.txt))"
    # hill10: the tenth climb's start states are the ninth climb's final states as far as they came back (docs/START10.md)
    [ -s $D/start_state.txt ] && [ "$(basename $H)" = hill10 ] && NOTE="start: the side's final state of the ninth climb, as far as it could be brought back on this machine ($(sed -n '1s/^state: //p' $D/start_state.txt))"
    $H/measure $TASK $side --official "$NOTE" || exit 1
  fi
  # What the side's compiler has of the task in its start state, and why not the rest (tools/survey.py): for the side to read.
  [ -s $D/as_written.txt ] || HILL_LIMIT_MAX=600 $H/run $TASK $side --gpu --untimed --limit 600 python $H/tools/survey.py $TASK $side > $D/as_written.txt 2> $D/work/as_written.err
done
python3 -I $H/tools/fill_start.py $TASK
