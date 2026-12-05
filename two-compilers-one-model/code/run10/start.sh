#!/bin/bash
# start.sh TASK: THE START of a climb on TASK (the tenth climb: task llm). Written again for hill10: the start.sh of
# the earlier climbs was lost with their machine; this one does what the tools of this harness say of it (run,
# measure.py, check.py, tools/after.sh, tools/audit.py, tools/tokens.py, tools/watch_pair.py, tools/gpuq.py,
# tools/mktask.sh) and what the third climb's start.sh, which was published, did.
#   1. tools/preflight10.sh TASK. Anything MISSING: REFUSED, nothing written (the lines are printed).
#      HILL_START_ACCEPT='REGEX': the MISSING lines that match are accepted, loudly, and recorded (for a line that
#      cannot be made right, such as other work of the machine on the GPU); every other line still refuses.
#   2. the private directory (the unannounced programs) is CLOSED: mode 000, as tools/after.sh leaves it, which
#      opens it again after the deadline.
#   3. the queue's server is started when none runs (tools/gpuq.py serve).
#   4. THE START: TASK/start_time (seconds since the epoch, now) and TASK/tc/deadline, TASK/vm/deadline (the start
#      + 10800). From this moment `measure` asks for a note that explains, the short limits of a climb hold, and
#      the tools of the preparation (putstart, checkstart, startrows, fill_start, putskill, mkprompts' inputs)
#      refuse the task. The deadlines are written first, start_time last: it is the one file all of them read.
#   5. tools/after.sh TASK is armed (it waits for the deadline and an empty queue, then runs the chain of
#      docs/START10.md): work_after/after_TASK.out. HILL_NO_AFTER=1: not.
#   6. it prints the two briefs' paths, the two descriptions the arms are launched under, what to write into
#      TASK/agents.json, and the watch's command. IT LAUNCHES NO AGENT: the experimenter does, at once.
# What was accepted and what the preflight said is kept in work_after/start_TASK.txt (not a side's to read).
# HILL_DRY=1: a trial. The task's directory is under HILL_DRY_ROOT (a directory under work_dry/), the queue is the
# dry one, after.sh is not armed and the private directory is HILL_PRIVATE or is left alone. Nothing of the
# experiment is touched.
H=/home/dev/local/hill10
TASK=$1
grep -q "\"$TASK\"" $H/tasks.json 2> /dev/null && [ -n "$TASK" ] && [ $# = 1 ] || { echo "start.sh TASK (one task of tasks.json: the tenth climb's is llm)" >&2; exit 2; }
if [ -n "$HILL_DRY" ]; then R=${HILL_DRY_ROOT:-$H/work_dry/default}; else R=$H; fi
case "$R" in "$H"|"$H"/work_dry/?*) ;; *) echo "start.sh: HILL_DRY_ROOT names a directory under $H/work_dry/" >&2; exit 2;; esac
T=$R/$TASK
P=${HILL_PRIVATE:-/home/dev/local/hill10_private}
[ -d $T/tc ] && [ -d $T/vm ] || { echo "start.sh: $T is not a task that is set up" >&2; exit 2; }
[ -e $T/start_time ] && { echo "start.sh: REFUSED: $TASK has started ($(date -u -d @$(cat $T/start_time | cut -d. -f1) +%FT%TZ)): there is no second start"; exit 1; }

# ---- 1. the preflight
SAID=$(bash $H/tools/preflight10.sh $TASK 2>&1); RC=$?
echo "$SAID" | grep -v "^OK "
LEFT=$(echo "$SAID" | grep "^MISSING ")
ACCEPTED=
if [ -n "$HILL_START_ACCEPT" ] && [ -n "$LEFT" ]; then
  ACCEPTED=$(echo "$LEFT" | grep -E -- "$HILL_START_ACCEPT")
  LEFT=$(echo "$LEFT" | grep -v -E -- "$HILL_START_ACCEPT")
fi
if [ "$RC" = 2 ] || [ -n "$LEFT" ] || ! echo "$SAID" | tail -1 | grep -q "^preflight10: "; then
  echo "start.sh: REFUSED: the preflight is not clean ($(echo "$LEFT" | grep -c "^MISSING ") line(s) above that nothing accepts). NOTHING WAS WRITTEN: $TASK has not started."
  exit 1
fi
if [ -n "$ACCEPTED" ]; then
  echo "start.sh: !!!!! ACCEPTED BY HILL_START_ACCEPT ($(echo "$ACCEPTED" | wc -l) line(s)): THE START IS TAKEN ALL THE SAME !!!!!"
  echo "$ACCEPTED"
fi

# ---- 2. the private directory: closed while the sides run
if [ -z "$HILL_DRY" ] || [ -n "$HILL_PRIVATE" ]; then
  chmod -R go-rwx $P && chmod g-s $P && chmod 000 $P || { echo "start.sh: REFUSED: $P could not be closed. NOTHING WAS WRITTEN: $TASK has not started."; exit 1; }
  echo "start.sh: the private directory $P is closed (mode $(stat -c %a $P)); tools/after.sh opens it after the deadline"
fi

# ---- 3. the queue's server
if python3 -I $H/tools/gpuq.py status | head -1 | grep -q "NOT running"; then
  mkdir -p $R/queue
  (cd $R/queue && setsid nohup python3 -I $H/tools/gpuq.py serve >> $R/queue/server.out 2>&1 < /dev/null &)
  sleep 2
  python3 -I $H/tools/gpuq.py status | head -1 | grep -q "NOT running" && { echo "start.sh: REFUSED: the queue's server did not start ($R/queue/server.out). NOTHING WAS WRITTEN: $TASK has not started."; exit 1; }
  echo "start.sh: the queue's server was started"
fi

# ---- 4. the start
mkdir -p $R/work_after
NOW=$(date +%s)
END=$((NOW + 10800))
for SIDE in tc vm; do echo $END > $T/$SIDE/deadline.new && mv $T/$SIDE/deadline.new $T/$SIDE/deadline; done
echo $NOW > $T/start_time.new && mv $T/start_time.new $T/start_time
{ echo "start.sh $TASK: started $(date -u -d @$NOW +%FT%TZ) ($NOW); deadline $(date -u -d @$END +%FT%TZ) ($END)"
  [ -n "$ACCEPTED" ] && { echo "ACCEPTED BY HILL_START_ACCEPT='$HILL_START_ACCEPT':"; echo "$ACCEPTED"; }
  echo "the preflight:"; echo "$SAID"; } > $R/work_after/start_$TASK.txt
echo "start.sh: $TASK STARTED at $(date -u -d @$NOW +%T) UTC ($NOW); the deadline of both sides is $(date -u -d @$END +%T) UTC ($END): $T/tc/deadline, $T/vm/deadline"

# ---- 5. what follows the deadline
if [ -n "$HILL_NO_AFTER" ] || [ -n "$HILL_DRY" ]; then
  echo "start.sh: tools/after.sh is NOT armed ($([ -n "$HILL_DRY" ] && echo "a trial" || echo HILL_NO_AFTER)); by hand: (cd $H && setsid nohup bash tools/after.sh $TASK > work_after/after_$TASK.out 2>&1 &)"
else
  (cd $H && setsid nohup bash $H/tools/after.sh $TASK > $R/work_after/after_$TASK.out 2>&1 < /dev/null &)
  echo "start.sh: tools/after.sh $TASK is armed: it waits for the deadline and an empty queue ($R/work_after/after_$TASK.out, $R/work_after/log.txt)"
fi

# ---- 6. what the experimenter does now
RUN=$(basename $H); RUN=${RUN#hill}
cat <<EOF

LAUNCH THE TWO ARMS NOW, at the same moment, each with its brief as the whole prompt and this description:
  side tc   $R/prompt_tc_$TASK.txt   description: "Hill-climb torch.compile on $TASK (run $RUN)"
  side vm   $R/prompt_vm_$TASK.txt   description: "Hill-climb torch.vm on $TASK (run $RUN)"
Then write $T/agents.json (tools/tokens.py and tools/audit.py find the transcripts by it):
  {"tc": "ID OF THE tc ARM", "vm": "ID OF THE vm ARM", "subagents_dir": "THE DIRECTORY THAT HOLDS agent-ID.jsonl"}
  (with "subagents_dir" alone the two are found by the descriptions above; docs/START10.md says where the directory is)
The watch: (cd $H && mkdir -p work_watch && setsid nohup bash tools/watch_loop.sh $TASK > work_watch/loop.out 2>&1 &), and after each of its exits again.
EOF
