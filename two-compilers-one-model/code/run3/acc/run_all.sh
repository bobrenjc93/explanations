#!/bin/bash
# run_all.sh [--dry-run] [--lanes N] [...]: the checks of RULES.md on every recorded state of both sides, after the
# deadline, then what they found. The work is in run_checks.py (which states, which jobs, in which order, on which
# lanes; every job is skipped when its result is there, so this can be stopped and started again) and verdict.py
# (acc/out/verdicts.json, which the page is drawn from). Arguments go to run_checks.py.
H=/home/dev/local/hill3
cd $H || exit 2
if [ "$1" != --dry-run ] && [ "$(date +%s)" -lt "$(cat $H/tc/deadline)" ] && [ -z "$HILL_BEFORE_DEADLINE" ]; then
  echo "run_all.sh: the deadline has not passed; the checks would take the GPU from the two sides. (--dry-run lists what would run.)"; exit 1
fi
mkdir -p acc/out
python3 -I acc/run_checks.py "$@" || exit 1
[ "$1" = --dry-run ] && exit 0
python3 -I acc/verdict.py
