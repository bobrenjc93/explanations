"""fill_start.py TASK: writes the start row of both sides (the first official row of TASK/{tc,vm}/log.jsonl) into
TASK/TASK.md, between the two marker lines. Run by tools/startrows.sh; before the start only.
Changed from hill6: eager's two numbers are the task's one reference (TASK/eager.json, `measure TASK eager`), not
the eager runs of the two start rows; a row has none of its own any more.
Changed from hill7 (the eighth climb is not a restart): a side whose start state was installed (tools/putstart.sh:
TASK/SIDE/start_state.txt, first line "state: ...") gets "its start state (`start_config.py` ...: STATE)" and whether
that state passed its checks before the row (TASK/SIDE/start_checks.json, tools/checkstart.sh); a side without that
file gets the stock configuration's line, as before."""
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


reference = json.load(open(f"{H}/{task}/eager.json")) if os.path.exists(f"{H}/{task}/eager.json") else sys.exit(f"fill_start: {task} has no eager reference (measure {task} eager)")
lines, eager, eager_unsynced = [], [v for v in reference["eager_qps_runs"] if v], [v for v in reference["eager_qps_unsynced_runs"] if v]
for side in ("tc", "vm"):
    path = f"{H}/{task}/{side}/log.jsonl"
    rows = [r for r in (json.loads(line) for line in open(path)) if r.get("kind") == "official"] if os.path.exists(path) else []
    if len(rows) != 1:
        sys.exit(f"fill_start: {task} {side} has {len(rows)} official rows; one is needed")
    counted = "" if rows[0].get("eligible") else " (THIS ROW DOES NOT COUNT AS A RESULT: " + (", ".join(rows[0].get("probes_failed") or []) or "its results are not eager's") + ")"
    D = f"{H}/{task}/{side}"
    state = next((line[len("state: "):].strip() for line in open(f"{D}/start_state.txt") if line.startswith("state: ")), None) if os.path.exists(f"{D}/start_state.txt") else None
    if state is None:
        lines.append(f"- {NAME[side]}: {pair(rows[0])}: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the\n"
                     f"  untouched tree and the model as it is written{counted}.")
        continue
    checks = json.load(open(f"{D}/start_checks.json")) if os.path.exists(f"{D}/start_checks.json") else {}
    KEYS = ("programs", "announced", "speed", "private", "private_programs")  # tools/checkstart.sh: the programs check (both parts) is among them since hill9
    passed = all(checks.get(k) is True or (k == "private" and checks.get(k) == "none") for k in KEYS)  # hill10: "none": no private probes in this experiment (checkstart.sh --private none)
    if not passed:
        print(f"fill_start: !!!!! {task} {side}: ITS START STATE HAS NOT PASSED ITS CHECKS (start_checks.json: " + ", ".join(f"{k} {json.dumps(checks.get(k))}" for k in KEYS) + "): TASK.md says so !!!!!")
    modules = [f for f in (os.listdir(f"{D}/tree/reusable") if os.path.isdir(f"{D}/tree/reusable") else []) if f not in ("__init__.py", "__pycache__")]
    lines.append(f"- {NAME[side]}: {pair(rows[0])}: its start state (`start_config.py`, which is your `config.py` at the start"
                 + (", with the modules in\n  your tree's `reusable/`" if modules else "") + f"): {state}{counted}. "
                 + ("It passed the announced checks and the programs check before this row was taken." if passed else "It was NOT checked before this row was taken."))
text = (f"Where each side starts (official measurements on this machine, taken before the start; {unit} with a\n"
        f"synchronization after every call / without one):\n"
        f"- eager: about {number(statistics.median(eager))} / {number(statistics.median(eager_unsynced))} ({number(min(eager))} to {number(max(eager))} in the three processes of the task's eager reference, taken once: every row of this task carries it).\n"
        + "\n".join(lines) + "\n")
path = f"{H}/{task}/TASK.md"
s = open(path).read()
a, b = "<!-- start rows: written by tools/fill_start.py -->\n", "<!-- end of start rows -->\n"
head, rest = s.split(a)
_, tail = rest.split(b)
open(path, "w").write(head + a + text + b + tail)
print(text)
