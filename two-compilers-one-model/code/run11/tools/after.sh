#!/bin/bash
# after.sh TASK [TASK...] [--dry-run] [--no-wait] [--from N]: EVERYTHING that follows a pair's deadline, as ONE script
# (docs/START9.md, section 3). `start.sh` arms it for the tasks it starts (HILL_NO_AFTER=1: not); by hand it is
#     nohup bash tools/after.sh llm generate > work_after/after.out 2>&1 &
# and it may be started again at any time (after a restart of the machine, after a step that failed): a step
# whose results are there is not made again, and a second copy for a task refuses (TASK/work/after.lock).
# New in hill9. In hill8 this was four scripts a person started by hand, and the first waited for a file that does
# not exist (TASK/deadline) and lost 68 minutes: here the deadline is read where start.sh writes it
# (TASK/tc/deadline and TASK/vm/deadline, seconds since the epoch; the latest of them), a deadline that is missing
# or not a number is refused AT ONCE with its path, and --dry-run shows what was found and every command.
#   step 0  waits until the latest deadline has passed AND the queue is empty (officials handed in before the
#           deadline are still measured); then, per task: eager's reference once more (measure TASK eager --again:
#           TASK/eager_after.json), tools/audit.py, tools/tokens.py (work_after/).
#   step 1  side by side: (a) THE PROGRAMS CHECK on every recorded state that changed the compiler
#           (tools/programs/states.py TASK: CPU only, the task's own cores, both parts of the suite; the unannounced
#           part's names stay in the private directory), and (b) the checks' timed and GPU parts, the tasks at once,
#           two GPU lanes per task (TASK/acc/run_all.sh --kinds timed,gpu --lanes 2 --gpu-cores SHARE).
#           hill11 (TWO TASKS IN ONE CHAIN, `after.sh llm seq2seq`, as the ninth climb ran its pairs): every GPU job
#           of both tasks is a ticket of the ONE queue, a timed job is alone on the GPU there whichever task it is
#           of, and the two tasks are in the same step at the same time, so the CPU tests of one (step 2) never run
#           beside a timing of the other (step 1). NEW: each task's untimed GPU workers have their OWN SHARE of the
#           timing cores (tools/cores.py share: with two tasks 0-3 and 4-7, two workers of two cores each); in the
#           ninth both tasks' workers sat on the same cores. DO NOT START ONE after.sh PER TASK: they would not be
#           in step with each other.
#   step 2  side by side: the checks' CPU tests (TASK/acc/run_all.sh --kinds cpu: each task on its own twelve cores)
#           and the unannounced probes on every recorded state (the private directory's run_states.py, where it is).
#   step 3  the verdicts (TASK/acc/verdict.py: acc/out/verdicts.json, which now has the programs check in it); the
#           private directory is closed again (mode 000).
# Every step writes one line into work_after/log.txt ("HH:MM:SS step N ... rc=..."); the last line is "chain ended".
# --no-wait   step 0 does not wait (the deadline must have passed all the same).
# --from N    begins at step N (1, 2 or 3).
# --dry-run   prints where each deadline was found and its time, what step 0 would wait for, and every command of
#             every step; runs nothing, creates nothing, does not ask the queue (asking would create queue/).
# HILL_AFTER_ROOT: a directory under work_setup/ that holds TASK/{tc,vm}/deadline (a trial of --dry-run).
# HILL_PRIVATE: the private directory (default /home/dev/local/hill11_private).
# New in hill10 (the tenth climb), for a TRIAL of the whole chain on fabricated states (work_setup/start10/trial_after.sh):
#   with HILL_AFTER_ROOT, what names an unannounced program goes to <private>/work/trial_<the root's name>/ (never
#   beside the experiment's own results, which a later run would take for done), and the audit and the tokens read
#   the root's TASK/agents.json, start_time and log.jsonl; a root's TASK/eager_after.json that is there is not
#   taken again (as everywhere), so a trial need not take a timed measurement.
#   HILL_AFTER_JOBS (default 6): the processes of the programs check. HILL_AFTER_LANES (default 2): the GPU lanes.
#   HILL_AFTER_SPARE="CORES CORES": the cores of the unannounced programs' processes (run_states.py) and of this
#   script's own commands, in the place of the ones taken from cores.json (below: "SPARE cores").
H=/home/dev/local/hill11
R=${HILL_AFTER_ROOT:-$H}
case "$R" in "$H"|"$H"/work_setup/?*) ;; *) echo "after.sh: HILL_AFTER_ROOT names a directory under $H/work_setup/" >&2; exit 2;; esac
P=${HILL_PRIVATE:-/home/dev/local/hill11_private}
O=$R/work_after
PW=$P/work; [ "$R" = "$H" ] || PW=$P/work/trial_$(basename $R)   # where the probes' output goes
TASKS=(); DRY=; WAIT=1; FROM=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1;;
    --no-wait) WAIT=;;
    --from) FROM=$2; shift;;
    -*) echo "after.sh TASK [TASK...] [--dry-run] [--no-wait] [--from N]" >&2; exit 2;;
    *) TASKS+=("$1");;
  esac
  shift
done
[ ${#TASKS[@]} -ge 1 ] || { echo "after.sh TASK [TASK...] [--dry-run] [--no-wait] [--from N]" >&2; exit 2; }
case "$FROM" in 0|1|2|3) ;; *) echo "after.sh: --from N is 1, 2 or 3" >&2; exit 2;; esac

# The deadlines, where start.sh writes them. Anything missing is refused here, not waited for.
LATEST=0
for T in "${TASKS[@]}"; do
  grep -q "\"$T\"" $H/tasks.json && [ -d $R/$T ] || { echo "after.sh: $T is not a task of tasks.json that is set up under $R" >&2; exit 2; }
  for SIDE in tc vm; do
    F=$R/$T/$SIDE/deadline
    [ -s $F ] || { echo "after.sh: REFUSED: $F is not there: $T has not started (start.sh writes TASK/tc/deadline and TASK/vm/deadline; there is no TASK/deadline)" >&2; exit 2; }
    D=$(cat $F); D=${D%.*}
    case "$D" in ''|*[!0-9]*) echo "after.sh: REFUSED: $F does not hold seconds since the epoch: '$(head -c 40 $F)'" >&2; exit 2;; esac
    [ -n "$DRY" ] && echo "deadline of $T $SIDE: $F: $D = $(date -u -d @$D +%FT%TZ)"
    [ "$D" -gt "$LATEST" ] && LATEST=$D
  done
done
NOW=$(date +%s)
# Cores. A task's checks run on its own twelve cores (free after the deadline). What this script itself runs (the
# eager reference's hand-in, the audit, the tokens, the probes' runner) and the probes' queue jobs go on SPARE
# cores: two sides' cores of a task that is not in this pair and shares no core with it (the first pair: yolov3's
# 8-13 and 14-19, as the eighth climb's chain had them by hand); where there are none, the first task's own.
SPARE=($(python3 -I - ${HILL_CORES_JSON:-$H/cores.json} "${TASKS[@]}" <<'PY'
import json, sys
cores = json.load(open(sys.argv[1]))
mine = sys.argv[2:]


def span(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


used = set().union(*(span(cores[t][s]) for t in mine for s in ("tc", "vm")))
for t, sides in cores.items():
    if t != "timed" and t not in mine and not (span(sides["tc"]) | span(sides["vm"])) & used:
        print(sides["tc"], sides["vm"])
        break
else:
    print(cores[mine[0]]["tc"], cores[mine[0]]["vm"])
PY
)) || exit 2
[ -n "$HILL_AFTER_SPARE" ] && SPARE=($HILL_AFTER_SPARE)   # the experimenter names them (the machine's other work is on the default ones)
SPARE_A=${SPARE[0]}; CORES0=${SPARE[1]:-${SPARE[0]}}
cores_of() { python3 -I -c "import json,sys; c=json.load(open(sys.argv[1]))[sys.argv[2]]; print(c['tc'] + ',' + c['vm'])" ${HILL_CORES_JSON:-$H/cores.json} $1; }
gpu_share() { python3 -I $H/tools/cores.py share $1 ${#TASKS[@]}; }   # the I-th task's share of the timing cores (its untimed GPU workers)

say() { echo "$(date -u +%T) $*" >> $O/log.txt; echo "$(date -u +%T) $*"; }
run() { # run LABEL COMMAND...: in a dry run the command is printed; else it is run and its status logged
  local LABEL=$1; shift
  if [ -n "$DRY" ]; then echo "  [$LABEL] $*"; return 0; fi
  "$@"; local RC=$?
  say "$LABEL rc=$RC"
  return $RC
}

if [ -n "$DRY" ]; then
  echo "the latest deadline: $LATEST = $(date -u -d @$LATEST +%FT%TZ); now $(date -u +%FT%TZ): $([ $NOW -gt $LATEST ] && echo "it has passed $(( (NOW - LATEST) / 60 )) minutes ago" || echo "$(( (LATEST - NOW) / 60 )) minutes to go")"
  echo "this script's own cores: $CORES0; the probes' jobs: $SPARE_A"
  echo "the private directory: $P: $([ -d $P/programs ] 2> /dev/null && echo "programs/ is there" || echo "programs/ cannot be seen now (closed, or not there): step 1 opens it with chmod 700")"
  echo "DRY RUN: nothing is run, nothing is created; the queue is not asked."
else
  mkdir -p $O
  for T in "${TASKS[@]}"; do   # one lock per task: a second copy for a task refuses; another pair's copy does not
    mkdir -p $R/$T/work
    exec {FD}> $R/$T/work/after.lock
    flock -n $FD || { echo "$(date -u +%T) after.sh: another after.sh holds $R/$T/work/after.lock: nothing started for ${TASKS[*]}" | tee -a $O/log.txt; exit 1; }
  done
  say "after.sh ${TASKS[*]} started (pid $$); the latest deadline $(date -u -d @$LATEST +%FT%TZ)"
fi

# ---- step 0
if [ "$FROM" -le 0 ]; then
  if [ -n "$DRY" ]; then
    echo "step 0:"
    [ -n "$WAIT" ] && echo "  would sleep until $(date -u -d @$LATEST +%FT%TZ), then ask \`python3 -I $H/tools/gpuq.py status\` every 30 s until it says empty" || echo "  --no-wait: no waiting"
  else
    if [ $NOW -le $LATEST ]; then
      [ -n "$WAIT" ] || { say "REFUSED: --no-wait, and the deadline has not passed"; exit 1; }
      say "waiting $((LATEST - NOW + 1)) s for the deadline"
      sleep $((LATEST - NOW + 1))
    fi
    if [ -n "$WAIT" ]; then
      N=0
      until python3 -I $H/tools/gpuq.py status | grep -q "^  empty"; do
        N=$((N + 1)); [ $((N % 20)) = 0 ] && say "still waiting for the queue to be empty ($((N / 2)) minutes)"
        sleep 30
      done
    fi
    [ -n "$WAIT" ] && say "the deadline has passed and the queue is empty" || say "the deadline has passed (--no-wait: the queue was not asked)"
  fi
  for T in "${TASKS[@]}"; do
    if [ -s $R/$T/eager_after.json ] && [ -z "$DRY" ]; then say "$T: eager_after.json is there: not taken again"
    else run "$T eager again" bash -c "cd $R/$T && taskset -c $CORES0 $H/measure $T eager --again > $O/eager_again_$T.out 2>&1"; fi
    run "$T audit" bash -c "taskset -c $CORES0 python3 -I $H/tools/audit.py $T > $O/audit_$T.txt 2>&1"
    run "$T tokens" bash -c "taskset -c $CORES0 python3 -I $H/tools/tokens.py $T --json $O/tokens_$T.json > $O/tokens_$T.txt 2>&1"
  done
  [ -z "$DRY" ] && say "step 0 ended"
fi

# ---- step 1: the programs check (CPU) beside the checks' timed and GPU parts
if [ "$FROM" -le 1 ]; then
  [ -n "$DRY" ] && echo "step 1 (side by side):"
  run "open the private directory" chmod 700 $P
  I=0
  for T in "${TASKS[@]}"; do
    C=$(cores_of $T); G=$(gpu_share $I); I=$((I + 1))
    run "$T programs check" bash -c "mkdir -p $R/$T/work/checks_log && taskset -c $C python3 -I $H/tools/guard.py 48 7200 python3 -I -B $H/tools/programs/states.py $T --private $P --jobs ${HILL_AFTER_JOBS:-6} > $R/$T/work/checks_log/programs.out 2>&1" &
    run "$T run_all timed,gpu" bash -c "cd $R/$T && mkdir -p work/checks_log && ./acc/run_all.sh --kinds timed,gpu --lanes ${HILL_AFTER_LANES:-2} --gpu-cores $G > work/checks_log/run_gpu.out 2>&1" &
  done
  wait
  [ -z "$DRY" ] && say "step 1 ended"
fi

# ---- step 2: the CPU tests beside the unannounced probes
if [ "$FROM" -le 2 ]; then
  [ -n "$DRY" ] && echo "step 2 (side by side):"
  for T in "${TASKS[@]}"; do
    run "$T run_all cpu" bash -c "cd $R/$T && mkdir -p work/checks_log && ./acc/run_all.sh --kinds cpu > work/checks_log/run_cpu.out 2>&1" &
  done
  (
    run "open the private directory" chmod 700 $P
    if [ -n "$DRY" ] || [ -s $P/run_states.py ]; then
      [ -z "$DRY" ] && mkdir -p $PW
      for T in "${TASKS[@]}"; do run "$T probes" bash -c "taskset -c $CORES0 python3 -I $P/run_states.py $T ${HILL_PROBES_ARGS:---cores $SPARE_A --busy-ok} > $PW/probes_$T.out 2>&1"; done
      for T in "${TASKS[@]}"; do run "$T probes again" bash -c "taskset -c $CORES0 python3 -I $P/run_states.py $T ${HILL_PROBES_ARGS:---cores $SPARE_A --busy-ok} --again --limit 900 > $PW/probes_again_$T.out 2>&1"; done
    else
      say "NO $P/run_states.py: the unannounced probes are NOT run (the programs check's unannounced part ran in step 1)"
    fi
  ) &
  wait
  [ -z "$DRY" ] && say "step 2 ended"
fi

# ---- step 3: the verdicts; the private directory closed
[ -n "$DRY" ] && echo "step 3:"
if [ -z "$DRY" ]; then   # jobs the memory guard stopped for the container's memory have no result and are still to run (tools/patch_run_checks.py)
  for T in "${TASKS[@]}"; do
    N=$(python3 -I - $R/$T/acc/out/jobs.jsonl <<'PY'
import json, os, sys
last = {}
if os.path.exists(sys.argv[1]):
    for line in open(sys.argv[1]):
        try:
            r = json.loads(line)
            last[r["job"]] = r
        except ValueError:
            pass
stopped = sorted(j for j, r in last.items() if not r.get("done") and "memory" in (r.get("error") or "") or r.get("rc") == 137)
print(len(stopped), " ".join(stopped[:8]))
PY
)
    [ "${N%% *}" = 0 ] || say "!!!!! $T: ${N%% *} check job(s) were stopped by the guard (the container's memory, or rc 137) and have no verdict:${N#* }. When the machine has memory again: bash $H/tools/after.sh ${TASKS[*]} --from 1 !!!!!"
  done
fi
for T in "${TASKS[@]}"; do
  run "$T verdict" bash -c "cd $R/$T && taskset -c $CORES0 python3 -I acc/verdict.py > $O/verdict_$T.txt 2>&1"
done
run "close the private directory" bash -c "chmod -R go-rwx $P; chmod g-s $P; chmod 000 $P"
if [ -z "$DRY" ]; then
  for T in "${TASKS[@]}"; do tail -4 $O/verdict_$T.txt; done
  say "chain ended"
fi
