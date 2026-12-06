#!/bin/bash
# watch_loop.sh TASK...: looks at the climbing pair every five minutes (tools/watch_pair.py) and EXITS, printing
# why, only when something needs the experimenter that was not reported before (a side idle for 20 minutes, a wait
# over its bound, a disturbed row, a stray, an official that does not count), or when the deadline has passed and
# the queue is empty. Start it again after each exit. Its files are under work_watch/ (not a side's to read): every
# look is appended to history.txt, the last is last.txt, what was reported is remembered in seen.txt (keep it for
# the second pair: the queue's log still holds the first pair's tickets, and a late one would be reported again).
# It looks from cores 74-77 (the other lines' cores: never a timing core or its twin).
# From hill7 (work_setup/watch/loop.sh): the same but for the paths.
H=/home/dev/local/hill11; W=$H/work_watch
[ $# -ge 1 ] || { echo "watch_loop.sh TASK... (the tasks of the climbing pair)"; exit 2; }
mkdir -p $W
touch $W/seen.txt
while :; do
  out=$(taskset -c 74-77 python3 -I $H/tools/watch_pair.py "$@" 2>&1)
  { echo "--- $(date -u +%T)"; echo "$out"; } >> $W/history.txt
  echo "$out" > $W/last.txt
  new=$(python3 -I - "$W/seen.txt" "$out" <<'PY'
import re, sys
seen_path, out = sys.argv[1], sys.argv[2]
line = next((l for l in out.split("\n") if l.startswith("NEEDS THE EXPERIMENTER: ")), "NEEDS THE EXPERIMENTER: the watcher printed no line: " + out[-200:].replace("\n", " "))
needs = line[len("NEEDS THE EXPERIMENTER: "):]
if needs != "nothing":
    seen = set(open(seen_path).read().split("\n"))
    fresh = []
    for need in needs.split("; "):
        key = re.sub(r"wrote nothing for \d+ minutes", "wrote nothing", need)   # one report per idle spell and side
        key = re.sub(r"\(\d+\)", "", key) if "hyperthreads" in key else key
        if key not in seen:
            fresh.append(need)
            with open(seen_path, "a") as f:
                f.write(key + "\n")
    print("; ".join(fresh))
PY
)
  if [ -n "$new" ]; then echo "NEEDS: $new"; exit 0; fi
  if echo "$out" | grep -q "DEADLINE PASSED" && python3 -I $H/tools/gpuq.py status | grep -q "^  empty"; then echo "DEADLINE PASSED AND THE QUEUE IS EMPTY"; exit 0; fi
  # an idle spell that ended may be reported again when the side falls idle anew
  echo "$out" | grep -q "idle [2-9][0-9] min" || { grep -v "wrote nothing" $W/seen.txt > $W/seen.new; mv $W/seen.new $W/seen.txt; }
  sleep 300
done
