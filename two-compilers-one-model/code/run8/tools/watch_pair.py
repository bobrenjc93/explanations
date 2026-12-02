"""watch_pair.py TASK...: one short look at a climbing pair for the experimenter: per side its official rows and best,
and ONLY what needs somebody: a side that wrote nothing for 20 minutes, a job that waited past the bound printed at
its hand-in, a row marked disturbed (a stray, throttling), a take thrown away, an official that failed or does not
count, a process busy on the timing cores' hyperthreads (96-103). Reads the sides' log.jsonl, their newest files'
times, and the queue's log and status. CPU only. tools/watch_loop.sh runs it every five minutes.
From hill7 (work_setup/watch/watch7.py, which watched the seventh climb's pair): the same but for the path."""
import json, os, subprocess, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
now = time.time()
needs = []
for task in sys.argv[1:]:
    T = f"{H}/{task}"
    start = float(open(f"{T}/start_time").read())
    left = (start + 10800 - now) / 60
    print(f"{task}: minute {(now - start) / 60:.0f} of 180" + (f", {left:.0f} left" if left > 0 else ", DEADLINE PASSED"))
    for side in ("tc", "vm"):
        D = f"{T}/{side}"
        rows = [json.loads(l) for l in open(f"{D}/log.jsonl") if l.strip()]
        off = [r for r in rows if r["kind"] == "official"]
        climb = [r for r in off if r.get("handed_time", r["time"]) > start]
        ok = [r for r in off if r.get("eligible")]
        best = max(ok, key=lambda r: r["qps"]) if ok else None
        newest = 0.0
        for d, subdirs, files in os.walk(D):
            subdirs[:] = [s for s in subdirs if s not in ("cache", "target", "target_engine", "__pycache__", "states", "prior", "tests", ".git")]
            for f in files:
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(d, f)))
                except OSError:
                    pass
        idle = (now - newest) / 60
        print(f"  {side}: {len(climb)} official in the climb ({sum(bool(r.get('eligible')) for r in climb)} count), best {best['qps']:,.0f} (start {off[0]['qps']:,.0f}), quick looks {len(rows) - len(off)}, idle {idle:.0f} min"
              + (f"; last official handed {time.strftime('%H:%M', time.gmtime(climb[-1]['handed_time']))} landed {time.strftime('%H:%M', time.gmtime(climb[-1]['time']))}: {climb[-1]['qps'] or 0:,.0f}, alone {climb[-1]['alone_s']:.0f} s" if climb else ""))
        if idle >= 20 and left > 0:
            needs.append(f"{task}/{side} wrote nothing for {idle:.0f} minutes")
        for r in rows:
            if r.get("handed_time", r["time"]) <= start:
                continue
            tag = f"{task}/{side} {r['kind']} handed {time.strftime('%H:%M:%S', time.gmtime(r['handed_time']))} ({r.get('qps') or 0:,.0f})"
            if any(r.get("strays") or []):
                needs.append(f"{tag}: STRAY {[s['what'] + ': ' + s['command'][:70] for look in r['strays'] for s in look][:2]}")
            elif r.get("disturbed"):
                needs.append(f"{tag}: DISTURBED (throttled periods {r.get('nr_throttled_while_timing')})")
            if r.get("thrown_away"):
                needs.append(f"{tag}: {len(r['thrown_away'])} take(s) thrown away for throttling")
            if r["kind"] == "official" and not r.get("eligible"):
                # The side's own business (its state raised, failed a probe, or did not fit a limit): `measure` told it.
                # Only a failure that is not one of those is the harness's or the machine's, and needs somebody.
                own = bool(r.get("probes_failed")) or r.get("accuracy_ok") is False
                for f in r.get("failed") or []:
                    try:
                        tail = open(f.get("log") or "").read()[-4000:]
                    except OSError:
                        tail = ""
                    if "Traceback" in tail or "limit" in str(f.get("failed")) or "no time left" in str(f.get("failed")):
                        own = True
                if not own:
                    needs.append(f"{tag}: does NOT count and its log shows no error of the side's: " + ("; ".join(str(f.get('failed'))[:90] for f in r.get('failed') or []) or "no process failed"))
            if any((v or 0) > 0.02 for v in r.get("frame_chunks_share") or []) and not r.get("keep_frame_chunks"):
                needs.append(f"{tag}: on a frame-stack boundary and the chunk was not kept")
log = f"{H}/queue/log.jsonl"
tickets = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
late = [t for t in tickets if t.get("wait_s") is not None and t["wait_s"] > (t.get("latest_start_s") or 0) + 5]
for t in late[-6:]:
    needs.append(f"ticket {t['n']} {t['owner']} {t['kind']} started {t['wait_s']:.0f} s after hand-in, its bound was {t['latest_start_s']:.0f} s (machine's lock {t.get('machine_wait_s') or 0:.0f} s)")
lim = [t for t in tickets if t.get("how") not in ("ended", None) and not str(t.get("how")).startswith("cancelled")]
refused = sum(1 for _ in open(f"{H}/queue/refused.jsonl")) if os.path.exists(f"{H}/queue/refused.jsonl") else 0
waits = sorted(t["wait_s"] for t in tickets if t.get("wait_s") is not None)
print(f"queue: {len(tickets)} tickets done, waits median {waits[len(waits) // 2] if waits else 0:.0f} s, longest {waits[-1] if waits else 0:.0f} s; over their bound {len(late)}; stopped at a limit or lost {len(lim)}; second requests refused {refused}")
status = subprocess.run(["python3", "-I", f"{H}/tools/gpuq.py", "status"], capture_output=True, text=True).stdout.strip().split("\n")
print("  now: " + ("; ".join(" ".join(l.split()[:3]) + " " + (l.split("  ")[-1].strip()[:40]) for l in status[1:6]) if len(status) > 1 else status[0]))
foreign = subprocess.run("ps -eo psr,pcpu,pid,comm --sort=-pcpu | awk 'NR>1 && $2>40 && $1>=96 && $1<=103 {print $1\":\"$4\"(\"$3\")\"}' | head -4 | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout.strip()
if foreign:
    needs.append(f"busy on the timing cores' hyperthreads right now: {foreign}")
print("NEEDS THE EXPERIMENTER: " + ("; ".join(needs) if needs else "nothing"))
