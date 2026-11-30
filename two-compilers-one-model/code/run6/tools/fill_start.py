"""fill_start.py TASK: writes the start row of both sides (the first official row of TASK/{tc,vm}/log.jsonl) into
TASK/TASK.md, between the two marker lines. Run by tools/startrows.sh; before the start only."""
import json, os, statistics, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = json.load(open(f"{H}/tasks.json"))
task = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in TASKS else sys.exit("fill_start.py TASK")
if os.path.exists(f"{H}/{task}/start_time"):
    sys.exit(f"fill_start: {task} has started")
NAME = {"tc": "`torch.compile`", "vm": "`torch.vm`"}
unit = TASKS[task]["unit"]


def number(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:,.1f}"


def pair(row, a="qps", b="qps_unsynced"):
    return f"{number(row[a])} / {number(row[b])}" if row.get(a) and row.get(b) else "FAILED"


lines, eager, eager_unsynced = [], [], []
for side in ("tc", "vm"):
    path = f"{H}/{task}/{side}/log.jsonl"
    rows = [r for r in (json.loads(line) for line in open(path)) if r.get("kind") == "official"] if os.path.exists(path) else []
    if len(rows) != 1:
        sys.exit(f"fill_start: {task} {side} has {len(rows)} official rows; one is needed")
    eager += [v for v in rows[0].get("eager_qps_runs") or [] if v]
    eager_unsynced += [v for v in rows[0].get("eager_qps_unsynced_runs") or [] if v]
    counted = "" if rows[0].get("eligible") else " (THIS ROW DOES NOT COUNT AS A RESULT: " + (", ".join(rows[0].get("probes_failed") or []) or "its results are not eager's") + ")"
    lines.append(f"- {NAME[side]}: {pair(rows[0])}: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the\n"
                 f"  untouched tree and the model as it is written{counted}.")
text = (f"Where each side starts (official measurements on this machine, taken before the start; {unit} with a\n"
        f"synchronization after every call / without one):\n"
        f"- eager: about {number(statistics.median(eager))} / {number(statistics.median(eager_unsynced))} ({number(min(eager))} to {number(max(eager))} in the processes of the two measurements).\n"
        + "\n".join(lines) + "\n")
path = f"{H}/{task}/TASK.md"
s = open(path).read()
a, b = "<!-- start rows: written by tools/fill_start.py -->\n", "<!-- end of start rows -->\n"
head, rest = s.split(a)
_, tail = rest.split(b)
open(path, "w").write(head + a + text + b + tail)
print(text)
