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
# The row's note is "start: WHICH" (the first line of start_state.txt), or as before for the stock configuration.
# hill11: a task of two tasks is given by name (startrows.sh llm; startrows.sh seq2seq): take both before the first
# start.sh (the last line of this header). The survey's job keeps its 600 s (before the start no side waits).
# Changed from hill6: the eager reference comes first (rows carry it); the survey is an untimed job of the queue
# (600 s: before the start the 300 s cap of a side's own job does not hold); no --give-way (the queue gives way).
# Take the start rows of EVERY task before the first start.sh: while a task climbs, the short limits hold (measure.py).
H=/home/dev/local/hill11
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
    # hill11 (the eleventh climb): a side with a start state says in its note WHICH state, in the words of the first
    # line of start_state.txt (llm: its best state of the tenth climb without what its reading refused). The tenth's
    # tool said "the side's best earlier state (WHICH)" and, in hill10, "the side's final state of the ninth climb".
    [ -s $D/start_state.txt ] && NOTE="start: $(sed -n '1s/^state: //p' $D/start_state.txt)"
    $H/measure $TASK $side --official "$NOTE" || exit 1
  fi
  # What the side's compiler has of the task in its start state, and why not the rest (tools/survey.py): for the side to read.
  # hill11: through tools/surveystart.sh, which also records WHAT was surveyed (work/as_written.state: the preflight compares).
  [ -s $D/as_written.txt ] || bash $H/tools/surveystart.sh $TASK $side
done
python3 -I $H/tools/fill_start.py $TASK
