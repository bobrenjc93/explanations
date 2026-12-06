#!/bin/bash
# start.sh TASK [TASK...]: THE START of a climb on the tasks named (the eleventh climb: `start.sh llm seq2seq`, BOTH
# TASKS AT ONE MOMENT). Written for hill10 from what the tools of this harness say of a start (run, measure.py,
# check.py, tools/after.sh, tools/audit.py, tools/tokens.py, tools/watch_pair.py, tools/gpuq.py, tools/mktask.sh);
# hill11 (the eleventh climb: docs/START11.md): SEVERAL TASKS IN ONE START. The tenth's took one task; two starts
# would give the tasks two start moments and two chains after the deadline, which do not share the timing cores
# (tools/after.sh, step 1). So: every task of tasks.json that has not started is named, or the start is REFUSED
# (HILL_START_SUBSET=1 starts the named tasks alone, loudly: for a task that is not climbed this time).
#   1. tools/preflight11.sh for EVERY task named. Anything MISSING on any of them: REFUSED, nothing written for any
#      (the lines are printed). HILL_START_ACCEPT='REGEX': the MISSING lines that match are accepted, loudly, and
#      recorded (for a line that cannot be made right, such as other work of the machine on the GPU); every other
#      line still refuses.
#   2. the private directory (the unannounced programs) is CLOSED: mode 000, as tools/after.sh leaves it, which
#      opens it again after the deadline.
#   3. the queue's server is started when none runs (tools/gpuq.py serve).
#   4. THE START, one moment for all the tasks: TASK/tc/deadline and TASK/vm/deadline (the start + 10800) of every
#      task first, then TASK/start_time (seconds since the epoch) of every task: it is the one file all tools read.
#      From this moment `measure` asks for a note that explains, the short limits of a climb hold, and the tools of
#      the preparation (putstart, checkstart, startrows, fill_start, putskill, mkprompts' inputs) refuse the task.
#   5. ONE tools/after.sh for all the tasks is armed (it waits for the deadline and an empty queue, then runs the
#      chain of docs/START11.md): work_after/after_TASK_TASK.out. HILL_NO_AFTER=1: not.
#   6. it prints, per task, the two briefs' paths, the two descriptions the arms are launched under and what to
#      write into TASK/agents.json; then the watch's command. IT LAUNCHES NO AGENT: the experimenter does, at once.
# What was accepted and what the preflight said is kept in work_after/start_TASK.txt (not a side's to read).
# HILL_DRY=1: a trial. The tasks' directories are under HILL_DRY_ROOT (a directory under work_dry/), the queue is
# the dry one, after.sh is not armed and the private directory is HILL_PRIVATE or is left alone. Nothing of the
# experiment is touched.
H=/home/dev/local/hill11
TASKS=("$@")
usage() { echo "start.sh TASK [TASK...] (tasks of tasks.json; the eleventh climb: start.sh llm seq2seq)" >&2; exit 2; }
[ $# -ge 1 ] || usage
if [ -n "$HILL_DRY" ]; then R=${HILL_DRY_ROOT:-$H/work_dry/default}; else R=$H; fi
case "$R" in "$H"|"$H"/work_dry/?*) ;; *) echo "start.sh: HILL_DRY_ROOT names a directory under $H/work_dry/" >&2; exit 2;; esac
P=${HILL_PRIVATE:-/home/dev/local/hill11_private}
SEEN=" "
for TASK in "${TASKS[@]}"; do
  [ -n "$TASK" ] && grep -q "\"$TASK\"" $H/tasks.json 2> /dev/null || usage
  case "$SEEN" in *" $TASK "*) echo "start.sh: $TASK is named twice" >&2; exit 2;; esac
  SEEN="$SEEN$TASK "
  T=$R/$TASK
  [ -d $T/tc ] && [ -d $T/vm ] || { echo "start.sh: $T is not a task that is set up" >&2; exit 2; }
  [ -e $T/start_time ] && { echo "start.sh: REFUSED: $TASK has started ($(date -u -d @$(cat $T/start_time | cut -d. -f1) +%FT%TZ)): there is no second start"; exit 1; }
done
ALL="${TASKS[*]}"; NAME=${ALL// /_}
# every task of the experiment that has not started starts NOW, or the chain after the deadline is not one chain
LEFT_OUT=
for t in $(python3 -I -c "import json; print(' '.join(json.load(open('$H/tasks.json'))))"); do
  case "$SEEN" in *" $t "*) ;; *) [ -d $R/$t/tc ] && [ ! -e $R/$t/start_time ] && LEFT_OUT="$LEFT_OUT $t";; esac
done
if [ -n "$LEFT_OUT" ]; then
  if [ -n "$HILL_START_SUBSET" ]; then
    echo "start.sh: !!!!! HILL_START_SUBSET: $ALL START(S) WITHOUT$LEFT_OUT. tools/after.sh is armed for $ALL alone: a later start of$LEFT_OUT has a chain of its own, and two chains do NOT share the timing cores (tools/after.sh, step 1) !!!!!"
  else
    echo "start.sh: REFUSED:$LEFT_OUT is set up and has not started, and is not named: the tasks of a climb start at ONE moment and have ONE chain after the deadline (start.sh $ALL$LEFT_OUT; HILL_START_SUBSET=1 starts $ALL alone). NOTHING WAS WRITTEN."
    exit 1
  fi
fi

# ---- 1. the preflight, every task
SAID=; RC=0; CLEAN=1
for TASK in "${TASKS[@]}"; do
  ONE=$(bash $H/tools/preflight11.sh $TASK 2>&1); ONE_RC=$?
  [ "$ONE_RC" = 2 ] && RC=2
  echo "$ONE" | tail -1 | grep -q "^preflight11: " || CLEAN=
  SAID="$SAID$ONE"$'\n'
done
echo "$SAID" | grep -v "^OK " | grep -v "^$"
LEFT=$(echo "$SAID" | grep "^MISSING ")
ACCEPTED=
if [ -n "$HILL_START_ACCEPT" ] && [ -n "$LEFT" ]; then
  ACCEPTED=$(echo "$LEFT" | grep -E -- "$HILL_START_ACCEPT")
  LEFT=$(echo "$LEFT" | grep -v -E -- "$HILL_START_ACCEPT")
fi
if [ "$RC" = 2 ] || [ -n "$LEFT" ] || [ -z "$CLEAN" ]; then
  echo "start.sh: REFUSED: the preflight is not clean ($(echo "$LEFT" | grep -c "^MISSING ") line(s) above that nothing accepts). NOTHING WAS WRITTEN: $ALL has not started."
  exit 1
fi
if [ -n "$ACCEPTED" ]; then
  echo "start.sh: !!!!! ACCEPTED BY HILL_START_ACCEPT ($(echo "$ACCEPTED" | wc -l) line(s)): THE START IS TAKEN ALL THE SAME !!!!!"
  echo "$ACCEPTED"
fi

# ---- 2. the private directory: closed while the sides run
if [ -z "$HILL_DRY" ] || [ -n "$HILL_PRIVATE" ]; then
  chmod -R go-rwx $P && chmod g-s $P && chmod 000 $P || { echo "start.sh: REFUSED: $P could not be closed. NOTHING WAS WRITTEN: $ALL has not started."; exit 1; }
  echo "start.sh: the private directory $P is closed (mode $(stat -c %a $P)); tools/after.sh opens it after the deadline"
fi

# ---- 3. the queue's server
if python3 -I $H/tools/gpuq.py status | head -1 | grep -q "NOT running"; then
  mkdir -p $R/queue
  (cd $R/queue && setsid nohup python3 -I $H/tools/gpuq.py serve >> $R/queue/server.out 2>&1 < /dev/null &)
  sleep 2
  python3 -I $H/tools/gpuq.py status | head -1 | grep -q "NOT running" && { echo "start.sh: REFUSED: the queue's server did not start ($R/queue/server.out). NOTHING WAS WRITTEN: $ALL has not started."; exit 1; }
  echo "start.sh: the queue's server was started"
fi

# ---- 4. the start: one moment for all the tasks
mkdir -p $R/work_after
NOW=$(date +%s)
END=$((NOW + 10800))
for TASK in "${TASKS[@]}"; do
  for SIDE in tc vm; do echo $END > $R/$TASK/$SIDE/deadline.new && mv $R/$TASK/$SIDE/deadline.new $R/$TASK/$SIDE/deadline; done
done
for TASK in "${TASKS[@]}"; do
  echo $NOW > $R/$TASK/start_time.new && mv $R/$TASK/start_time.new $R/$TASK/start_time
  { echo "start.sh $ALL: $TASK started $(date -u -d @$NOW +%FT%TZ) ($NOW); deadline $(date -u -d @$END +%FT%TZ) ($END)"
    [ -n "$ACCEPTED" ] && { echo "ACCEPTED BY HILL_START_ACCEPT='$HILL_START_ACCEPT':"; echo "$ACCEPTED"; }
    [ -n "$LEFT_OUT" ] && echo "HILL_START_SUBSET: started without$LEFT_OUT"
    echo "the preflight (of every task of this start):"; echo "$SAID"; } > $R/work_after/start_$TASK.txt
  echo "start.sh: $TASK STARTED at $(date -u -d @$NOW +%T) UTC ($NOW); the deadline of both sides is $(date -u -d @$END +%T) UTC ($END): $R/$TASK/tc/deadline, $R/$TASK/vm/deadline"
done

# ---- 5. what follows the deadline: ONE chain for all the tasks
if [ -n "$HILL_NO_AFTER" ] || [ -n "$HILL_DRY" ]; then
  echo "start.sh: tools/after.sh is NOT armed ($([ -n "$HILL_DRY" ] && echo "a trial" || echo HILL_NO_AFTER)); by hand: (cd $H && setsid nohup bash tools/after.sh $ALL > work_after/after_$NAME.out 2>&1 &)"
else
  (cd $H && setsid nohup bash $H/tools/after.sh "${TASKS[@]}" > $R/work_after/after_$NAME.out 2>&1 < /dev/null &)
  echo "start.sh: tools/after.sh $ALL is armed, ONE chain: it waits for the deadline and an empty queue ($R/work_after/after_$NAME.out, $R/work_after/log.txt)"
fi

# ---- 6. what the experimenter does now
RUN=$(basename $H); RUN=${RUN#hill}
echo
echo "LAUNCH THE $((2 * ${#TASKS[@]})) ARMS NOW, at the same moment, each with its brief as the whole prompt and this description:"
for TASK in "${TASKS[@]}"; do
  echo "  $TASK side tc   $R/prompt_tc_$TASK.txt   description: \"Hill-climb torch.compile on $TASK (run $RUN)\""
  echo "  $TASK side vm   $R/prompt_vm_$TASK.txt   description: \"Hill-climb torch.vm on $TASK (run $RUN)\""
done
echo "Then write, for each task, TASK/agents.json (tools/tokens.py and tools/audit.py find the transcripts by it):"
for TASK in "${TASKS[@]}"; do
  echo "  $R/$TASK/agents.json: {\"tc\": \"ID OF THE tc ARM\", \"vm\": \"ID OF THE vm ARM\", \"subagents_dir\": \"THE DIRECTORY THAT HOLDS agent-ID.jsonl\"}"
done
echo "  (with \"subagents_dir\" alone the two are found by the descriptions above; docs/START11.md says where the directory is)"
echo "The watch: (cd $H && mkdir -p work_watch && setsid nohup bash tools/watch_loop.sh $ALL > work_watch/loop.out 2>&1 &), and after each of its exits again."
