"""fill_start.py TASK: writes the start rows of both sides (the first two official rows of TASK/{tc,vm}/log.jsonl)
into TASK/TASK.md, between the two marker lines. Run by tools/startrows.sh; before the start only."""
import json, os, statistics, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
task = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("yolov3", "llm") else sys.exit("fill_start.py TASK")
if os.path.exists(f"{H}/{task}/start_time"):
    sys.exit(f"fill_start: {task} has started")
NAME = {"tc": "`torch.compile`", "vm": "`torch.vm`"}
unit = {"yolov3": "images/s", "llm": "tokens/s"}[task]


def pair(row, a="qps", b="qps_unsynced"):
    return f"{row[a]:,.0f} / {row[b]:,.0f}" if row.get(a) and row.get(b) else "FAILED"


lines, eager, eager_unsynced = [], [], []
for side in ("tc", "vm"):
    path = f"{H}/{task}/{side}/log.jsonl"
    rows = [r for r in (json.loads(line) for line in open(path)) if r.get("kind") == "official"] if os.path.exists(path) else []
    if len(rows) < 2:
        sys.exit(f"fill_start: {task} {side} has {len(rows)} official rows; two are needed")
    for r in rows[:2]:
        eager += [v for v in r.get("eager_qps_runs") or [] if v]
        eager_unsynced += [v for v in r.get("eager_qps_unsynced_runs") or [] if v]
    counted = "" if rows[0].get("eligible") and rows[1].get("eligible") else " (A ROW HERE DOES NOT COUNT: look at the log)"
    lines.append(f"- {NAME[side]}: the dashboard's configuration {pair(rows[0])} (the curve's origin); its final configuration of the fourth\n"
                 f"  climb, on this build, {pair(rows[1])} (the state its tree and `config.py` are in at the start){counted}.")
text = (f"Where each side starts (official measurements on this machine, taken before the start; {unit} with a\n"
        f"synchronization after every call / without one):\n"
        f"- eager: about {statistics.median(eager):,.0f} / {statistics.median(eager_unsynced):,.0f} ({min(eager):,.0f} to {max(eager):,.0f} in the processes of the four measurements).\n"
        + "\n".join(lines) + "\n")
path = f"{H}/{task}/TASK.md"
s = open(path).read()
a, b = "<!-- start rows: written by tools/fill_start.py -->\n", "<!-- end of start rows -->\n"
head, rest = s.split(a)
_, tail = rest.split(b)
open(path, "w").write(head + a + text + b + tail)
print(text)
