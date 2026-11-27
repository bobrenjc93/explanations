#!/bin/bash
# watch.sh [SECONDS]: waits up to SECONDS (default 520) and prints one status block: official rows and best per side,
# minutes since each side last wrote a file. Returns early if a side has written
# nothing for 20 minutes (an agent that sits blocked) or when the deadline has passed.
H=/home/dev/local/hill3
END=$(( $(date +%s) + ${1:-520} ))
idle() { # minutes since the newest file under a side's directory (caches and build output aside)
  local newest
  newest=$(find $H/$1 -type f -not -path "*/cache/*" -not -path "*/target/*" -not -path "*/__pycache__/*" -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
  echo $(( ( $(date +%s) - ${newest%.*} ) / 60 ))
}
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 30
  [ "$(idle tc)" -ge 20 ] && break
  [ "$(idle vm)" -ge 20 ] && break
  [ "$(date +%s)" -ge "$(cat $H/tc/deadline)" ] && break
done
echo "$(date -u +%T)  left: $(( ( $(cat $H/tc/deadline) - $(date +%s) ) / 60 )) min"
for s in tc vm; do
  python3 - "$H/$s/log.jsonl" "$s" "$(idle $s)" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
off = [r for r in rows if r["kind"] == "official"]
ok = [r for r in off if r.get("eligible")]
best = max(ok, key=lambda r: r["qps"], default=None)
last = off[-1] if off else None
print(f"{sys.argv[2]}: {len(off)} official ({len(ok)} count), best {best['qps']:.0f}" + (f" [{best['note'][:60]}]" if best else "")
      + (f"; last {last['qps'] or 0:.0f} at {last['utc'][11:16]} [{last['note'][:50]}]" if last else "") + f"; idle {sys.argv[3]} min")
PY
done
