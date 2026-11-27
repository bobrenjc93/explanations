#!/bin/bash
# run_start.sh: the third climb's own first rows: the official measurement of each side's starting configuration
# (the first row of its log.jsonl). Waits first, for at most 20 minutes, until the container is under its CPU
# quota (1-minute load under 34): a row taken over the quota is too low.
H=/home/dev/local/hill3
n=0; until [ "$(cut -d. -f1 /proc/loadavg)" -lt 34 ] || [ $n -ge 120 ]; do sleep 10; n=$((n+1)); done
echo "== $(date -u +%T) load $(cut -d' ' -f1 /proc/loadavg) after waiting $((n * 10)) s"
for side in tc vm; do
  echo "== $(date -u +%T) start $side"
  $H/measure $side --official "start: the dashboard's configuration"
done
echo "== $(date -u +%T) done"
touch $H/base/run_start.done
