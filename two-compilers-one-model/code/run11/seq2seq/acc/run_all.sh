#!/bin/bash
# run_all.sh [--dry-run] [--kinds timed,gpu,cpu] [--lanes N] [...]: the checks of TASK.md on every recorded state of
# both sides of task seq2seq, after the deadline, then what they found. Called by tools/after.sh from the task's
# directory (`./acc/run_all.sh --kinds timed,gpu --lanes 2`, then `./acc/run_all.sh --kinds cpu`); by hand at any
# time after the deadline. The work is in run_checks.py (which states, which jobs, in which order, on which lanes;
# every job is skipped when its result is there, and a job the memory guard stopped for the container's memory is
# still to run, so this can be stopped and started again) and verdict.py (acc/out/verdicts.json). The arguments go
# to run_checks.py.
# REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from tools/after.sh and the third climb's run_all.sh.
A=$(cd "$(dirname "$0")" && pwd)
T=$(dirname "$A")
cd "$T" || exit 2
DRY=; for a in "$@"; do [ "$a" = --dry-run ] && DRY=1; done
if [ -z "$DRY" ] && [ -z "$HILL_BEFORE_DEADLINE" ]; then
  for SIDE in tc vm; do   # where start.sh writes them: TASK/tc/deadline and TASK/vm/deadline (there is no TASK/deadline)
    D=$(cat "$T/$SIDE/deadline" 2> /dev/null); D=${D%.*}
    case "$D" in ''|*[!0-9]*) echo "run_all.sh: $T/$SIDE/deadline is not there or does not hold seconds since the epoch: the task has not started. (--dry-run lists what would run.)"; exit 1;; esac
    if [ "$(date +%s)" -le "$D" ]; then
      echo "run_all.sh: the deadline of $SIDE has not passed; the checks would take the GPU from the two sides. (--dry-run lists what would run.)"; exit 1
    fi
  done
fi
[ -n "$DRY" ] || mkdir -p acc/out
python3 -I -B acc/run_checks.py "$@" || exit 1
[ -n "$DRY" ] && exit 0
python3 -I -B acc/verdict.py
