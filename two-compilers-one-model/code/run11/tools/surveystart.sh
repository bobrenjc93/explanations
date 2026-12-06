#!/bin/bash
# surveystart.sh TASK SIDE: the survey of a side's START STATE (its current config.py and tree; tools/survey.py) into
# TASK/SIDE/as_written.txt: one UNTIMED job of the queue. Before the start only; a started task is refused.
# hill11 (the eleventh climb): this was work_setup/start10/survey.sh in the tenth; tools/startrows.sh now calls it
# (it made the survey itself and left no record of what was surveyed, so the preflight asked for a second one).
# Taken AGAIN when it is run again: what was there is kept as TASK/SIDE/work/as_written_before_STAMP.txt. Run it
# again after anything of the tree or config.py changes (an engine or kernel change before the start).
# It writes TASK/SIDE/work/as_written.state: the two checksums of what it surveyed (tools/statesum.sh: the state,
# the compiler), which tools/preflight11.sh holds against the directory as it is.
# HILL_SURVEY_LIMIT: the job's limit in seconds (default 600: before the start no side waits behind it; whoever
# prepares the experiment beside other work of the machine sets 300, a side's own cap).
set -e
H=/home/dev/local/hill11
TASK=${1:?surveystart.sh TASK SIDE}; SIDE=${2:?surveystart.sh TASK SIDE}
D=$H/$TASK/$SIDE
L=${HILL_SURVEY_LIMIT:-600}
[ -e $H/$TASK/start_time ] && { echo "surveystart.sh: $TASK has started: not touched"; exit 1; }
mkdir -p $D/work
if HILL_LIMIT_MAX=$L $H/run $TASK $SIDE --gpu --untimed --limit $L python $H/tools/survey.py $TASK $SIDE > $D/work/as_written.new 2> $D/work/as_written.err && [ -s $D/work/as_written.new ]; then
  [ -s $D/as_written.txt ] && mv $D/as_written.txt $D/work/as_written_before_$(date -u +%m%d_%H%M%S).txt
  mv $D/work/as_written.new $D/as_written.txt
  echo "$(bash $H/tools/statesum.sh $D) $(bash $H/tools/statesum.sh $D compiler) $(date -u +%FT%TZ)" > $D/work/as_written.state
  echo "surveystart.sh: $TASK/$SIDE/as_written.txt: $(wc -l < $D/as_written.txt) lines ($(sha256sum < $D/as_written.txt | cut -c1-16)); state $(bash $H/tools/statesum.sh $D 2>/dev/null | head -1)"
else
  echo "surveystart.sh: the survey FAILED (status $?): $D/work/as_written.err:"; tail -15 $D/work/as_written.err; exit 1
fi
