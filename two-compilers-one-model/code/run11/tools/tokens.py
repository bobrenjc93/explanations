"""tokens.py TASK [--json OUT]: for each side of TASK (a task of tasks.json), what its agent had spent (tokens, time)
when each official measurement was taken. Reads the agents' transcripts (one usage record per model response,
with a timestamp) and the sides' log.jsonl. The transcripts are found by the agents' ids in
/home/dev/local/hill11/TASK/agents.json ({"tc": ID, "vm": ID, "subagents_dir": the directory of the transcripts}),
or else by their descriptions ("Hill-climb torch.compile on TASK (run N)" and "Hill-climb torch.vm on TASK (run
N)", N the number in this experiment's directory name, as tools/audit.py has it: hill10 is "(run 10)"; the file as
it was published said "(run 9)" whatever the directory). A side whose transcript is not found has its points
without tokens.
Changed from hill6: a point's minute and tokens are taken at the row's `handed_time` (the harness records it at
hand-in, before any wait); hill6 computed it as time - lock_wait_s - held_s, which rows since hill7 do not have. And
the directory of the transcripts has no default: agents.json names it ("subagents_dir"), or HILL_SUBAGENTS does.
New in hill10: with HILL_AFTER_ROOT (a trial of tools/after.sh under work_setup/) the task's agents.json, start_time
and the sides' log.jsonl are read from that root's TASK."""
import datetime, glob, json, os, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # /home/dev/local/hill11
SUB = os.environ.get("HILL_SUBAGENTS") or ""  # where the agents' transcripts are; else "subagents_dir" in agents.json
RUN = os.path.basename(H)[4:] or "1"
TR = os.environ.get("HILL_AFTER_ROOT") or H  # where TASK/agents.json, start_time and SIDE/log.jsonl are
WANT = {"tc": f"Hill-climb torch.compile on {{task}} (run {RUN})", "vm": f"Hill-climb torch.vm on {{task}} (run {RUN})"}


def stamp(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def transcript(task, side):
    agents = {}
    if os.path.exists(f"{TR}/{task}/agents.json"):
        agents = json.load(open(f"{TR}/{task}/agents.json"))
    sub = agents.get("subagents_dir", SUB)
    if not sub:
        return None
    if agents.get(side):
        path = os.path.join(sub, f"agent-{agents[side]}.jsonl")
        return path if os.path.exists(path) else None
    found = []
    for meta in glob.glob(os.path.join(sub, "agent-*.meta.json")):
        try:
            if json.load(open(meta)).get("description") == WANT[side].format(task=task):
                found.append(meta.replace(".meta.json", ".jsonl"))
        except (OSError, ValueError):
            pass
    found = [p for p in found if os.path.exists(p)]
    return max(found, key=os.path.getmtime) if found else None


def usage(path):
    """(time, input, cache write, cache read, output) per response, in order; a response is written in several
    records with the same id, the last of which has its final counts."""
    last, first = {}, None
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line that is being written
        if first is None and row.get("timestamp"):
            first = stamp(row["timestamp"])
        message = row.get("message")
        if row.get("type") == "assistant" and isinstance(message, dict) and message.get("usage"):
            u = message["usage"]
            last[message["id"]] = (stamp(row["timestamp"]), u.get("input_tokens", 0), u.get("cache_creation_input_tokens", 0),
                                   u.get("cache_read_input_tokens", 0), u.get("output_tokens", 0))
    return first, sorted(last.values())


def spent(records, until):
    total = [0, 0, 0, 0]
    for t, *counts in records:
        if t <= until:
            total = [a + b for a, b in zip(total, counts)]
    return dict(zip(("input", "cache_write", "cache_read", "output"), total))


def handed(r):
    """When a row's state was handed in for measurement (measure.py records it before any wait)."""
    return r.get("handed_time") or r["time"]


def collect(task):
    out = {}
    for side in ("tc", "vm"):
        log = os.path.join(TR, task, side, "log.jsonl")
        rows = []
        for line in (open(log) if os.path.exists(log) else ()):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a line that is being written
        path = transcript(task, side)
        first, records = usage(path) if path else (None, [])
        start = first
        if os.path.exists(f"{TR}/{task}/start_time"):
            start = float(open(f"{TR}/{task}/start_time").read())
        points, best, best_unsynced = [], 0.0, 0.0
        for r in rows:
            if r.get("kind") != "official" or "time" not in r:
                continue
            minutes = max(0.0, (handed(r) - start) / 60) if start else 0.0
            best = max(best, r.get("qps") or 0.0) if r.get("eligible") else best
            best_unsynced = max(best_unsynced, r.get("qps_unsynced") or 0.0) if r.get("eligible") else best_unsynced
            points.append({
                "note": r.get("note", ""), "utc": r.get("utc", ""), "qps": r.get("qps"), "eligible": bool(r.get("eligible")), "best": best, "minutes": minutes,
                "qps_unsynced": r.get("qps_unsynced"), "best_unsynced": best_unsynced, "eager_qps": r.get("eager_qps"), "eager_qps_unsynced": r.get("eager_qps_unsynced"),
                "tokens": spent(records, handed(r)) if path else None, "probes_failed": r.get("probes_failed"), "unit": r.get("unit"),
                "changed": len(r.get("changed") or []), "sha": r.get("sha"), "error_ratio": r.get("error_over_eager_error"),
                "n": r.get("n"), "spread": r.get("spread"), "load1": r.get("load1"), "disturbed": r.get("disturbed"),
            })
        end = records[-1][0] if records else None
        out[side] = {"start": start, "transcript_found": bool(path), "responses": len(records), "total": spent(records, float("inf")) if path else None,
                     "minutes": max(0.0, (end - start) / 60) if end and start else None, "points": points}
    return out


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in json.load(open(f"{H}/tasks.json")) else sys.exit("tokens.py TASK [--json OUT]")
    out = collect(task)
    for side in ("tc", "vm"):
        print(f"== {side}: {out[side]['responses']} responses; tokens so far {out[side]['total']}")
        for p in out[side]["points"]:
            t = p["tokens"] or {}
            print(f"  {p['utc'][11:19]}  {p['minutes']:6.1f} min  out {t.get('output', 0) / 1e3:7.1f}k  cache-read {t.get('cache_read', 0) / 1e6:7.1f}M"
                  f"  {p['qps'] or 0:7.0f} (unsynced {p['qps_unsynced'] or 0:.0f}) {p.get('unit') or ''}  {'ok ' if p['eligible'] else 'NO '} files {p['changed']:2d}  {p['note'][:70]}")
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
