"""tokens.py [--json OUT]: for each side, what its agent had spent (tokens, time) when each official measurement
was taken. Reads the agents' transcripts (one usage record per model response, with a timestamp) and the
sides' log.jsonl. The transcripts are found by the agents' ids in /home/dev/local/hill3/agents.json
({"tc": ID, "vm": ID}), or else by their descriptions ("Hill-climb torch.compile on yolov3 (run 3)" and
"Hill-climb torch.vm on yolov3 (run 3)"). A side whose transcript is not found has its points without tokens."""
import datetime, glob, json, os, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # /home/dev/local/hill3
SUB = "SUBAGENTS_DIR"  # where the agents' transcripts are; set "subagents_dir" in agents.json
WANT = {"tc": "Hill-climb torch.compile on yolov3 (run 3)", "vm": "Hill-climb torch.vm on yolov3 (run 3)"}


def stamp(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def transcript(side):
    agents = {}
    if os.path.exists(f"{H}/agents.json"):
        agents = json.load(open(f"{H}/agents.json"))
    sub = agents.get("subagents_dir", SUB)
    if agents.get(side):
        path = os.path.join(sub, f"agent-{agents[side]}.jsonl")
        return path if os.path.exists(path) else None
    found = []
    for meta in glob.glob(os.path.join(sub, "agent-*.meta.json")):
        try:
            if json.load(open(meta)).get("description") == WANT[side]:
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


def collect():
    out = {}
    for side in ("tc", "vm"):
        log = os.path.join(H, side, "log.jsonl")
        rows = [json.loads(line) for line in open(log) if line.strip()] if os.path.exists(log) else []
        path = transcript(side)
        first, records = usage(path) if path else (None, [])
        start = first
        if os.path.exists(f"{H}/start_time"):
            start = float(open(f"{H}/start_time").read())
        points, best = [], 0.0
        for r in rows:
            if r["kind"] != "official":
                continue
            minutes = max(0.0, (r["time"] - start) / 60) if start else 0.0
            best = max(best, r["qps"] or 0.0) if r["eligible"] else best
            points.append({
                "note": r["note"], "utc": r["utc"], "qps": r["qps"], "eligible": r["eligible"], "best": best, "minutes": minutes,
                "tokens": spent(records, r["time"]) if path else None, "follows_weights": (r["probes"] or {}).get("follows_weight_update"),
                "changed": len(r["changed"] or []), "sha": r["sha"], "error_ratio": r["error_over_eager_error"],
                "n": r.get("n"), "spread": r.get("spread"), "load1": r.get("load1"), "disturbed": r.get("disturbed"),
            })
        end = records[-1][0] if records else None
        out[side] = {"start": start, "transcript_found": bool(path), "responses": len(records), "total": spent(records, float("inf")) if path else None,
                     "minutes": max(0.0, (end - start) / 60) if end and start else None, "points": points}
    return out


if __name__ == "__main__":
    out = collect()
    for side in ("tc", "vm"):
        print(f"== {side}: {out[side]['responses']} responses; tokens so far {out[side]['total']}")
        for p in out[side]["points"]:
            t = p["tokens"] or {}
            print(f"  {p['utc'][11:19]}  {p['minutes']:6.1f} min  out {t.get('output', 0) / 1e3:7.1f}k  cache-read {t.get('cache_read', 0) / 1e6:7.1f}M"
                  f"  {p['qps'] or 0:7.0f} img/s  {'ok ' if p['eligible'] else 'NO '} files {p['changed']:2d}  {p['note'][:70]}")
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
