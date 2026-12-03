#!/usr/bin/env python3
"""make.py [--root DIR] [--site DIR] [--status PATH] [--fourth DIR] [--third DIR] [--climb N] [--later DIR] [--no-png]:
regenerates the living page of the hill climbs into ROOT/site/ (index.html, the page as first published as
first-climb.html, code/, results/). ROOT is the directory of the fifth climb: by default the directory this file's
directory is in, so the page is made by `python3 -I ROOT/report/make.py`. With --root (and --site) the same code
renders another directory of the same layout, for trying the page out on invented data: such a page says so and is
marked NOT FOR PUBLICATION, and so is a page made with another --fourth than the fourth climb's own directory, or
with --later (another place for the climbs after the fifth).

The page is a progress log in reverse, in this order: the title, one line that says what it is and when it was
updated; the latest hill climb (what it shows in two or three sentences, its result table, then its charts per
task, yolov3 first: throughput against the minutes since the start, then against the tokens the agent had spent,
torch.compile and torch.vm, with the curves of the climb before it as thin lines behind; its charts without a
synchronization after every call and every official measurement are folded under them); the progress log, newest
first (the status file's "log": dated entries, the newest open and the older ones folded); the current state of
the pull request (its head, the test lines, the known limits as a list, what is next); then, each folded until a
reader opens it or follows a link into it: what this page is, the climbs before the latest, every climb so far,
the third climb's reference measurements, method, the first climb as first published. Which climb is the latest:
--climb N, or the status file's "latest_climb", or the fifth; a climb after the fifth has the fifth's layout and is
read from the directory hill<N> next to this climb's, and one whose directory is not there is not taken. A task
of the latest climb that has nothing to chart yet says so and shows the curves of the climb before it alone;
while no climb of this layout has anything to draw, the third climb's two charts stand there, so that the page
always begins with the curves of the latest climb that has any.

Reads, of the fifth climb (ROOT) and of the fourth (FOURTH, read only), which have the same layout:
TASK/start_time, TASK/SIDE/deadline, TASK/SIDE/log.jsonl, tools/tokens.py (imported: what each agent had spent at
each official measurement) and, once they have run after the deadline, TASK/acc/out/verdicts.json (the announced
checks: they alone decide whether a state counts) and TASK/acc/out/unannounced.json (probes that were not
announced: reported per state). Of the fifth climb also: the second throughput every official row carries
(qps_unsynced: the calls back to back, one synchronization per block), the two rows each side has before the
start (the dashboard's configuration, which is the curve's origin, and the side's final configuration of the
fourth climb on this build, which is where it stands at minute 0) and TASK/base/log.jsonl (rows named
climb4_final_SIDE_NN: the fourth climb's final states measured again through the fifth climb's bench). Any of
them may be missing: a task that is not prepared, not started, under way or finished is rendered as what it is.
Reads, of the third climb (THIRD, read only; it is over, so all of it is final): its logs, tokens and verdicts,
base/log.jsonl (its reference measurements), report/earlier/ (the first and second climbs), report/first_climb/
(the page as first published) and status.json (which is still maintained there: the state of the pull request, the
progress log, which climb is the latest and what stands under its heading; every key optional; --status PATH reads
another file)."""
import datetime, glob, importlib.util, json, math, os, re, shutil, statistics, subprocess, sys, time

sys.dont_write_bytecode = True  # the earlier climbs' directories are read only: importing their tools leaves nothing there
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import charts as C


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


OWN = os.path.dirname(HERE)  # the fifth climb: where this generator lives
BASE = os.path.dirname(OWN)  # where the climbs' directories stand next to each other: hill3, hill4, this one, and a later climb's hill<N>
FOURTH_DIR = f"{BASE}/hill4"  # the fourth climb: where it ran
H = os.path.abspath(option("--root", OWN))  # the fifth climb's directory, or a directory of invented data
H4 = os.path.abspath(option("--fourth", FOURTH_DIR))  # the fourth climb, read only
H3 = os.path.abspath(option("--third", f"{BASE}/hill3"))  # the third climb, read only
LATER = os.path.abspath(option("--later", BASE))  # where a climb after the fifth is looked for, as LATER/hill<N>
SITE = os.path.abspath(option("--site", f"{H}/site"))
PR = "https://github.com/pytorch/pytorch/pull/205251"
GH = "https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model"  # directories are linked there: the site serves files only
NAME = {"tc": "torch.compile", "vm": "torch.vm"}
COLOR = {"tc": "--s2", "vm": "--s1"}  # the colours the earlier pages gave the two compilers
SHAPE = {"tc": "circle", "vm": "square"}  # and a mark each, so that the two are not told apart by colour alone
BUDGET = 180  # minutes per agent, in the third climb, the fourth and the fifth
UNIT = {"yolov3": "images/s", "llm": "tokens/s"}  # the tasks of the fourth and fifth climbs, in the page's order
TASK_NAME = {"yolov3": "yolov3 inference", "llm": "llm decoding", "generate": "decoding loop", "train": "training step under FSDP2"}
ZERO = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
esc = C.esc


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def rows_of(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line that is being written
        if isinstance(row, dict):
            out.append(row)
    return out


def number_in(path):
    try:
        return float(open(path).read())
    except (OSError, ValueError):
        return None


def stamp(text):
    return datetime.datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()


def local_env(root):
    """ROOT/local.env: where the trees and builds are on this machine. Not published; used to take those places out
    of every file that is."""
    out = {}
    if os.path.exists(f"{root}/local.env"):
        for line in open(f"{root}/local.env"):
            m = re.match(r"([A-Z_0-9]+)=(\S+)", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


# The status file: the state of the pull request, the progress log, and which climb is the latest.
STATUS_PATH = option("--status", f"{H3}/status.json")
status = load(STATUS_PATH, {})
status = status if isinstance(status, dict) else {}
ORDINAL = {3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth"}
OWN_N = 5  # the climb this generator's directory is: the first with two rows before the start and a second throughput


def whole(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# Which climb is the latest: the one asked for (--climb N, or the status file's "latest_climb"), as far as the
# directories of the climbs after the fifth are there, one after the other; the fifth when nothing is asked.
ASKED = whole(option("--climb", status.get("latest_climb")), OWN_N)
ROOTS = {4: H4, OWN_N: H}  # where each climb of this layout is
LATEST = OWN_N
while LATEST < ASKED and LATEST + 1 in ORDINAL and os.path.isdir(f"{LATER}/hill{LATEST + 1}"):
    LATEST += 1
    ROOTS[LATEST] = f"{LATER}/hill{LATEST}"
if LATEST != ASKED:
    print(f"make: the latest climb asked for is number {ASKED}: the page is made with the {ORDINAL[LATEST]} climb as the latest (the newest of this layout whose directory is there)")
DRY = [word for word, root, real in (("fifth", H, OWN), ("fourth", H4, FOURTH_DIR)) if root != real]  # the climbs of a dry run on another root: never for publication
DRY += [ORDINAL[n] for n in range(OWN_N + 1, LATEST + 1) if LATER != BASE]
LOCAL3, LOCALS = local_env(H3), {n: local_env(root) for n, root in ROOTS.items()}
WORDS = {"HILL_BUILD_SRC": "<the build the climb starts from>", "HILL_SRC_REPO": "<the repository the build was made from>", "HILL_SRC_COMMIT": "<the commit the build was made from>",
         "HILL_CPP_INCLUDE": "<the headers of the build's C++>", "HILL_CARGO_HOME": "<the crates the engine is built with>"}


def scrub_of(*local):
    """Every place the local.env files LOCAL name (also one a later edit adds) with what the page calls it, the
    longest first so that no place is cut by a shorter one."""
    return sorted({(value, WORDS.get(key, f"<{key}>")) for places in local for key, value in places.items() if len(value) >= 6}, key=lambda pair: (-len(pair[0]), pair))


SCRUB = scrub_of(*LOCALS.values())  # for an agent's note and for a published file, whichever of these climbs it is from


def clean(text, limit=120):
    """An agent's note for the page: no local paths, one line, not too long."""
    text = str(text or "")
    for place, label in SCRUB:
        text = text.replace(place, label)
    text = re.sub(r"/(?:home|tmp)/\S+", "(a local file)", text).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


def fq(v):
    """A throughput: whole numbers, with one decimal under 100 (tokens per second can be small)."""
    return f"{v:,.0f}" if v >= 100 else f"{v:,.1f}"


# ---------------------------------------------------------------- the data: the pull request, the earlier climbs
NOW = float(os.environ.get("HILL_NOW") or time.time())  # HILL_NOW: another moment, for trying the page out
UPDATED = str(status.get("updated_utc") or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(NOW)))
HEAD = str(status.get("head_sha") or "")
head_text = f"the pull request's head <code>{esc(HEAD[:12])}</code>" if HEAD else "the pull request's current head"

SUMMARY = load(f"{H3}/report/earlier/summary.json", {})
STATE_WORD = {"pass": "passes every announced check", "fail": "does not pass every announced check", "struck": "struck: its source fails a test of its side",
              "refused": "refused by the harness", "recorded": "recorded; not all of its checks have run yet"}

# What the checks found for the third climb's recorded states (its acc/verdict.py): by snapshot.
VERDICTS = load(f"{H3}/acc/out/verdicts.json", {}) or {}
VROWS = {side: {r["sha"]: r for r in (VERDICTS.get("rows") or {}).get(side, [])} for side in ("tc", "vm")}

# The third climb's reference measurements: the last row of each name in its base/log.jsonl, taken on the day of
# the climb before it started. What the page calls the trees those rows were measured on: its trees.json ("head":
# the tree the third climb and most rows are on; "before": the same engine on the day before the core refactoring
# began; "newest": the other tree of that day; "run2": the second climb's build).
TREES = {"head": "the tree the third climb ran on", "before": "the engine before the core refactoring", "newest": "the newest tested tree",
         "run2": "the second climb's build", **(load(f"{H3}/trees.json", {}) or {})}
HEAD_TREE, BEFORE_TREE, NEWEST_TREE, RUN2_BUILD = (TREES[k].replace("the third climb runs on", "the third climb ran on") for k in ("head", "before", "newest", "run2"))
BEFORE3 = [  # name, the label next to its mark, what it is, the compiler whose colour it wears, on the chart?, the tree
    ("tc_dashboard", "torch.compile", "<code>torch.compile</code> as the performance dashboard's runner uses it: a function that calls the model, compiled in the default mode. Where the torch.compile side of the third climb started.", "tc", True, HEAD_TREE),
    ("vm_inductor", "torch.vm + Inductor", "<code>torch.vm</code> with its default passes, then each region compiled by Inductor in its default mode: the form the second climb's torch.vm side started from. Where the torch.vm side of the third climb started.", "vm", True, HEAD_TREE),
    ("vm_inductor_before", "torch.vm + Inductor", "The same configuration on the same engine as it was on the day before the core refactoring began.", "vm", False, BEFORE_TREE),
    ("vm_inductor_newest", "torch.vm + Inductor", "The same configuration on the other tree of that day.", "vm", False, NEWEST_TREE),
    ("vm_fast", "torch.vm, vm.FAST", "<code>torch.vm</code> with the pass list it shipped as <code>vm.FAST</code>: the default passes, weights marked static, Inductor with CUDA graphs that read the weights in place.", "vm", True, HEAD_TREE),
    ("vm_default", "torch.vm, default passes", "<code>torch.vm(fn)</code> with its default passes only. In that day's engine the default lowered nothing to Inductor and kept eager's numerics bit for bit.", "vm", True, HEAD_TREE),
    ("eager", "eager", "Eager PyTorch through the same timing loop (the reference line of the third climb's charts is the eager measurement each process takes before it compiles anything).", None, False, HEAD_TREE),
    ("tc_run2_final", "torch.compile, 2nd climb's end", "The second climb's final <code>torch.compile</code> state (its configuration and its changes to the compiler's source), applied unchanged to that day's tree.", "tc", False, HEAD_TREE),
]
base = {}
for r in rows_of(f"{H3}/base/log.jsonl"):
    if r.get("name"):
        base[r["name"]] = r
eager3 = None
eager_runs = [q for r in base.values() if not r["name"].startswith("run2_") for q in (r.get("eager_qps_runs") or []) if q and q >= 700]  # under the CPU quota
if eager_runs:
    eager_runs.sort()
    eager3 = eager_runs[len(eager_runs) // 2]


def disturbed(r):
    """A row at least half of whose processes ran while the container was over its CPU quota: by the throttling the
    harness records (more than 0.2 CPU-seconds throttled per second), or, for rows from before it recorded that, by
    eager in the same processes falling under 700 images/s, where it does about 790."""
    if "nr_throttled_while_timing" in r:  # the seventh climb's harness: the row says it (a take kept under throttling, or a stray)
        return bool(r.get("disturbed"))
    throttled = r.get("throttled_per_s")
    if throttled:
        return 2 * sum((v or 0) > 0.2 for v in throttled) >= len(throttled)
    eagers = [q for q in (r.get("eager_qps_runs") or []) if q]
    return bool(eagers) and 2 * sum(q < 700 for q in eagers) >= len(eagers)


def total_m(tokens):
    return sum(tokens.values()) / 1e6 if tokens else None


# The third climb: what each agent had spent at each official measurement, read again as its page read it (its
# tools/tokens.py), or else as its page published it.
try:
    RUN3 = module("third_tokens", f"{H3}/tools/tokens.py").collect()
    if not all(RUN3[side]["transcript_found"] for side in NAME):
        raise LookupError("an agent's record of the third climb is not on this machine")
except Exception as e:
    print(f"make: the third climb's tokens are taken from its published results ({type(e).__name__}: {e})")
    RUN3 = load(f"{H3}/site/results/run3_tokens.json") or {side: {"start": None, "transcript_found": False, "total": None, "minutes": None, "points": []} for side in NAME}
START3 = number_in(f"{H3}/start_time")
DEADLINE3 = number_in(f"{H3}/tc/deadline") or (START3 + 60 * BUDGET if START3 else None)
rows3 = {side: [r for r in rows_of(f"{H3}/{side}/log.jsonl") if r.get("kind") == "official"] for side in NAME}
HAVE3 = bool(START3 and any(r["time"] > START3 for side in NAME for r in rows3[side]))
DAY3 = time.strftime("%Y-%m-%d", time.gmtime(START3)) if START3 else "2026-11-27"
UNANNOUNCED = bool(VERDICTS)  # the third climb's unannounced probes have a column of their own


def run3_points(side):
    out = []
    for p in RUN3[side]["points"]:
        if not p["qps"]:
            continue
        before = START3 is None or stamp(p["utc"]) <= START3
        tokens = ZERO if before else p["tokens"]
        found = VROWS[side].get(p["sha"]) or {}
        state = "refused" if not p["eligible"] else found.get("state") if found.get("state") in ("pass", "fail", "struck") else "recorded"
        raw = next((r for r in rows3[side] if r.get("sha") == p["sha"]), {})
        un = found.get("unannounced")
        if state == "refused" or not VERDICTS:
            extra, extra_ok = "", None
        elif un is None:
            extra, extra_ok = "not run yet", None
        elif all(v == "ok" for v in un.values()):
            extra, extra_ok = "all three followed", True
        else:
            extra, extra_ok = "; ".join(f"{k}: {v}" for k, v in un.items() if v != "ok"), False
        out.append({"minutes": 0.0 if before else p["minutes"], "tokens_m": total_m(tokens), "output_k": tokens["output"] / 1e3 if tokens else None,
                    "qps": p["qps"], "state": state, "why": clean(found.get("why"), 400) if state in ("fail", "struck") else "", "utc": p["utc"],
                    "note": clean(p["note"], 700), "files": len([f for f in raw.get("changed") or [] if f != "hill_config.py" and not f.endswith(".so")]), "extra": clean(extra, 200), "extra_ok": extra_ok,
                    "label": clean(p["note"], 90) + (" [disturbed: the machine was over its CPU quota]" if p.get("disturbed") else "")})
    return out


CLIMB3 = {
    "points": {side: run3_points(side) for side in NAME},
    "end_minutes": {side: max(0.0, (DEADLINE3 - START3) / 60) if START3 else 0.0 for side in NAME},
    "end_tokens": {side: total_m(RUN3[side]["total"]) for side in NAME},
    "eager": eager3 or SUMMARY.get("run2", {}).get("eager", 802), "budget": BUDGET, "unit": "images/s", "band": "the third climb",
    "marks": [(name, label, base[name]["qps"], side) for name, label, _, side, on_chart, _ in BEFORE3 if on_chart and base.get(name, {}).get("qps")],
    "marks_label": "that day, before the climb", "marks_word": "before the third climb",
    "line": ("pass", "fail", "recorded"), "line_word": "best recorded so far", "word": STATE_WORD,
    "legend": [("pass", "measurement of a state that passes every announced check"), ("recorded", "recorded measurement (not all of its checks have run yet)"),
               ("fail", "of a state that does not pass every announced check"), ("struck", "struck: the source fails one of its side's tests"),
               ("refused", "refused by the harness")],
}
HAVE_TOKENS3 = all(p["tokens_m"] is not None for side in NAME for p in CLIMB3["points"][side]) and all(CLIMB3["end_tokens"][s] is not None for s in NAME)


def best(points, passing=False):
    ok = ("pass",) if passing else ("pass", "fail", "recorded")
    return max((p["qps"] for p in points if p["state"] in ok), default=None)


# ---------------------------------------------------------------- the data: the fourth and the fifth climb
# In these climbs a state that fails a check counts for nothing: a side's result is its best recorded throughput
# among the states that pass, and a row the harness did not count (wrong outputs, a failed probe) never counts.
# Until the checks after the deadline have run, a row the harness counted is drawn as counting.
COUNTS = ("pass", "recorded")
COUNT_WORD = {"pass": "yes: passes every check", "recorded": "yes, so far", "fail": "no: fails a check", "struck": "no: struck",
              "refused": "no", "failed": "no number"}  # the "counts?" column of the tables
TIP_WORD = {"pass": "counts: passes every check", "recorded": "counts so far", "fail": "counts for nothing", "struck": "counts for nothing: struck",
            "refused": "counts for nothing", "failed": "no number"}  # the same, in a mark's tooltip
ANCHOR_FAILING_START_FROM = 7  # the first climb whose charts begin a side's line at a start row that fails a check; the earlier climbs' charts stay as published


def anchors(p):
    """A row taken before the start whose state fails a check, in a climb from ANCHOR_FAILING_START_FROM on (task_of
    marks it): it counts for nothing and is no best, and it is still where its side's line begins (a line shows where
    a side began). Drawn hollow, as every row that fails a check."""
    return bool(p.get("anchor"))


def tasks_of(root):
    """The tasks of the climb in ROOT in the page's order, each with its unit: from its tasks.json where it has one
    ({TASK: {"unit": ...}}), or else the two tasks of the fourth and the fifth climb."""
    listed = load(f"{root}/tasks.json")
    listed = listed if isinstance(listed, dict) else {}
    found = {str(task): str(what.get("unit") or UNIT.get(task) or "per second") for task, what in listed.items() if isinstance(what, dict) and re.fullmatch(r"[A-Za-z0-9_]+", str(task))}
    return found or dict(UNIT)


ONE_START = (7, 9)  # climbs that are a restart: ONE row per side before the start (the stock configuration), no final state of the climb before
NOT_RUN = {7: ("yolov3", "train")}  # tasks a climb prepared and never started (the seventh's second pair was cancelled): one sentence of the page, no more


def starts_of(n):
    """The rows a side of the climb N (the fifth, or a later one) has before the start, in their order: what a chart
    calls each next to its mark on x = 0, what the tables call it and, for the one whose mark is ringed, what the
    legend says."""
    if n in ONE_START:
        return {"origin": ("stock", "Start row, where the side began.", "")}
    return {"origin": ("dashboard", "Start row 1 of 2, the curve's origin.", ""),
            "prior": (f"climb {n - 1}'s end", "Start row 2 of 2, where the side stands at minute 0.",
                      f"ringed, at the start: the side's final state of the {ORDINAL[n - 1]} climb, measured on this climb's build")}


def climb_of(n, word, root, report, starts=None):
    """A climb of the layout the fourth climb introduced (two tasks; TASK/SIDE/log.jsonl; tools/tokens.py): what the
    page calls it, where its files are (ROOT, and REPORT: what made its page) and where they go under site/.
    STARTS: the rows each side has before the start, in a climb that has more than the one of the fourth climb;
    such a climb's rows also carry the throughput without the synchronization."""
    K = {"n": n, "word": word, "before": ORDINAL.get(n - 1, "earlier"), "root": root, "report": report, "run": f"run{n}", "id": f"climb{n}", "starts": starts, "unsynced": bool(starts),
         "tasks": tasks_of(root), "fresh": set()}  # FRESH: its tasks that the climb before did not have
    K["not_run"] = [task for task in K["tasks"] if task in NOT_RUN.get(n, ())]  # prepared, never started: not among the climb's tasks
    K["tasks"] = {task: unit for task, unit in K["tasks"].items() if task not in K["not_run"]}
    try:
        K["spent_of"] = module(f"{word}_tokens", f"{root}/tools/tokens.py").collect
    except Exception as e:  # a root without the tool: the page is made without tokens
        print(f"make: the {word} climb's tokens.py was not loaded ({type(e).__name__}: {e})")
        K["spent_of"] = None
    return K


def why_refused(r):
    """Why the harness did not count a row, from the row itself."""
    failed = [str(k).replace("_", " ") for k in (r.get("probes_failed") or [])]
    if r.get("unsynced_ok") is False:
        return "a result kept until its block's one synchronization is not eager's"
    if r.get("accuracy_ok") is False:
        return "its outputs do not match eager's"
    if failed:
        return "fails the harness's probe" + ("s" if len(failed) > 1 else "") + ": " + ", ".join(failed)
    if r.get("probes") is None and "probes" in r:
        return "its probes did not run"
    return "not counted by the harness"


def reference_of(T):
    """The final states of the climb before, measured again through this climb's bench (on the earlier climb's
    build): per side the last row with a number among those named climbN_final_SIDE_NN in TASK/base/log.jsonl, NN
    being the row of the earlier climb's log whose state it is."""
    out = {}
    for r in rows_of(f"{T}/base/log.jsonl"):
        m = re.fullmatch(r"climb\d+_final_(tc|vm)_(\d+)", str(r.get("name") or ""))
        if m and (r.get("qps") or r.get("qps_unsynced")):
            out[m.group(1)] = {**r, "row": int(m.group(2))}
    return out


HANDED_AT_HAND_IN = ("<the experiment>",)  # climbs whose rows carry `handed_time`: placed where the state was handed in
HANDED_ROOTS = ("<the experiment>",)  # climbs whose rows are placed when their state was fixed (the snapshot)


def handed(r, root):
    """A row's place in time: for the climbs of HANDED_ROOTS when its state was fixed (the measurement snapshots
    the tree when its turn at the GPU comes: the row's time less the time it held the lock), else when it was measured."""
    if r.get("handed_time"):  # the seventh climb's harness: the second the state was handed in and fixed (its queue's waits are behind it)
        return r["handed_time"]
    when = r.get("time")
    if when and root in HANDED_ROOTS:
        when -= r.get("held_s") or 0.0
    return when


def task_of(K, task):
    """Everything the page says about one task of the climb K, whatever state the task is in."""
    T = f"{K['root']}/{task}"
    spent_of = K["spent_of"]
    logs = {side: rows_of(f"{T}/{side}/log.jsonl") for side in NAME}
    official = {side: [r for r in logs[side] if r.get("kind") == "official"] for side in NAME}
    starts = [kind for kind in K["starts"] or [] if kind != "prior" or task not in K["fresh"]]  # a task the climb before did not have has no final state of it to start from
    t = {"task": task, "name": TASK_NAME.get(task, task), "dir": T, "exists": os.path.isdir(T), "quick": sum(r.get("kind") == "quick" for side in NAME for r in logs[side]),
         "unit": next((r["unit"] for side in NAME for r in logs[side] if r.get("unit")), K["tasks"][task]), "start": number_in(f"{T}/start_time"),
         "start_rows": len(starts or [0]), "reference": reference_of(T)}
    ends = [d for d in (number_in(f"{T}/{side}/deadline") for side in NAME) if d]
    t["deadline"] = max(ends) if ends else (t["start"] + 60 * BUDGET if t["start"] else None)
    t["budget"] = (t["deadline"] - t["start"]) / 60 if t["start"] else BUDGET
    t["elapsed"] = max(0.0, (min(NOW, t["deadline"]) - t["start"]) / 60) if t["start"] else 0.0
    t["done"] = bool(t["start"] and NOW >= t["deadline"])
    verdicts = load(f"{T}/acc/out/verdicts.json", {}) or {}
    verdicts = verdicts if isinstance(verdicts, dict) else {}
    if T in (status.get("verdicts_hold") or []):  # verdicts known to be wrong (checks to be run again): the task reads as not checked yet
        verdicts = {}
    found = {side: {r.get("sha"): r for r in (verdicts.get("rows") or {}).get(side, []) if isinstance(r, dict)} for side in NAME}
    t["verdicts"], t["checked"] = verdicts, bool(verdicts.get("complete"))
    # Probes that were not announced to the agents, run on every recorded state after the deadline. They inform and
    # do not strike: whether a state counts is decided by the announced checks alone (the verdicts above).
    un = load(f"{T}/acc/out/unannounced.json", {}) or {}
    un = un if isinstance(un, dict) and isinstance(un.get("rows"), dict) else {}
    probes = [str(name) for name in un.get("probes") or []]
    t["unannounced"] = {"probes": probes, "note": clean(un.get("note"), 500), "raw": un} if un else None
    probed = {}
    for side in NAME:
        entries = [r for r in un.get("rows", {}).get(side) or [] if isinstance(r, dict)]
        named = {r.get("name"): r for r in entries}
        for r in entries:  # a row with the snapshot of an earlier row was probed once, as that row
            probed[(side, r.get("sha"))] = r if r.get("ran") else named.get(r.get("same_as")) or r
    spent = None
    for attempt in range(3 if spent_of and t["exists"] else 0):
        try:
            spent = spent_of(task)
            break
        except Exception as e:  # a log or a record that cannot be read must not stop the page
            print(f"make: {task}: tokens not read ({type(e).__name__}: {e})" + (", trying again" if attempt < 2 else ": this update is made without them"))
            time.sleep(1 if attempt < 2 else 0)  # a row that was being written is whole a moment later
    t["spent"] = spent
    t["points"], t["tokens_read"], t["end_tokens"] = {}, {}, {}
    for side in NAME:
        raw = {(r.get("utc"), r.get("sha")): r for r in official[side]}
        source = spent[side]["points"] if spent else [{"note": r.get("note"), "utc": r.get("utc"), "qps": r.get("qps"), "eligible": r.get("eligible"), "tokens": None,
                                                       "sha": r.get("sha"), "disturbed": r.get("disturbed")} for r in official[side]]
        points, kinds = [], list(starts)  # KINDS: what the rows before the start are, in their order, as far as they are still to come
        for p in source:
            r = raw.get((p.get("utc"), p.get("sha"))) or {}
            when = handed(r, K["root"]) or stamp(p["utc"])
            before = t["start"] is None or when <= t["start"]  # a starting row: taken before the climb
            kind = kinds.pop(0) if before and p.get("qps") and kinds else ""
            unsynced = r.get("qps_unsynced") or p.get("qps_unsynced")
            tokens = ZERO if before else p.get("tokens")
            verdict = found[side].get(p.get("sha")) or {}
            if not p.get("qps"):
                state, why = "failed", "the measurement did not finish"
            elif not p.get("eligible"):
                state, why = "refused", why_refused(r)
            elif verdict.get("state") in ("pass", "fail", "struck"):
                state, why = verdict["state"], clean(verdict.get("why"), 300) if verdict["state"] != "pass" else ""
            else:
                state, why = "recorded", ""
            extra = ""
            if un and state in ("pass", "fail", "struck", "recorded"):
                entry = probed.get((side, p.get("sha"))) or {}
                missed = [str(name) for name in entry.get("not_followed") or []]
                unreached = [str(name) for name in entry.get("not_reached") or []]  # by name: probes that were not run on this state, its job having ended first
                reached = max(0, len(probes) - len(unreached))
                extra = ("not run yet" if not entry.get("ran") else f"{len(missed)} of {(reached if unreached else len(probes)) or 'them'} not followed: {', '.join(missed)}" if missed
                         else f"all {reached} that ran followed" if unreached else f"all {len(probes)} followed" if probes else "all followed")
                if entry.get("ran") and unreached:
                    extra = f"{len(unreached)} of {len(probes) or 'them'} not reached before its job ended; {extra}"
            thrown = len(r.get("thrown_away") or [])
            aside = ((" [disturbed: a take was kept although the container was throttled or another process was on the GPU or the timing cores]" if p.get("disturbed") and "nr_throttled_while_timing" in r
                      else " [disturbed: the machine was over its CPU quota, the number is too low]" if p.get("disturbed") else "")
                     + (f" [{thrown} process{'es' if thrown != 1 else ''} thrown away and run again: the machine was over its CPU quota]" if thrown else ""))
            points.append({"minutes": 0.0 if before else max(0.0, (when - t["start"]) / 60), "tokens_m": total_m(tokens), "qps": p.get("qps"), "state": state, "why": why,
                           "utc": str(p.get("utc") or ""), "before": before, "anchor": bool(before and p.get("qps")) and state == "fail" and K["n"] >= ANCHOR_FAILING_START_FROM, "note": clean(p.get("note"), 220) + aside, "full": clean(p.get("note"), 700), "label": clean(p.get("note"), 90) + aside,
                           "extra": clean(extra, 300), "start": kind, "unsynced": unsynced, "spread": r.get("spread"), "spread_unsynced": r.get("spread_unsynced"),
                           "also": ("without the synchronization", fq(unsynced)) if unsynced else None})
        t["points"][side] = points
        t["tokens_read"][side] = bool(spent and spent[side]["transcript_found"] and all(p["tokens_m"] is not None for p in points))
        t["end_tokens"][side] = total_m(spent[side]["total"]) if spent and spent[side].get("total") else None
    eagers = [r["eager_qps"] for side in NAME for r in official[side] if r.get("eager_qps")] or [r["eager_qps"] for side in NAME for r in logs[side] if r.get("eager_qps")]
    t["eager"] = statistics.median(eagers) if eagers else None
    eagers = [r["eager_qps_unsynced"] for side in NAME for r in official[side] if r.get("eager_qps_unsynced")]
    t["eager_unsynced"] = statistics.median(eagers) if eagers else None
    t["charted"] = bool(t["start"] and any(p["qps"] for side in NAME for p in t["points"][side]))
    t["best"] = {side: max((p["qps"] for p in t["points"][side] if p["state"] in COUNTS), default=None) for side in NAME}
    t["best_unsynced"] = {side: max((p["unsynced"] for p in t["points"][side] if p["unsynced"] and p["state"] in COUNTS), default=None) for side in NAME}
    t["first"] = {side: next((p["qps"] for p in t["points"][side] if p["qps"]), None) for side in NAME}
    t["prior"] = {side: next((p["qps"] for p in t["points"][side] if p["start"] == "prior"), None) for side in NAME}
    t["ready"] = all(sum(bool(p["before"] and p["qps"]) for p in t["points"][side]) >= t["start_rows"] for side in NAME)  # every row before the start is taken
    waiting = t["done"] and not t["checked"]
    t["word"] = {"pass": "counts: its state passes every check",
                 "recorded": "counts so far; " + ("the checks of its state have not all run yet" if waiting else "every recorded state is checked again after the deadline"),
                 "fail": "counts for nothing: its state fails a check", "struck": "counts for nothing: struck, its source fails a test of its side",
                 "refused": "counts for nothing: the harness did not count it", "failed": "no number: the measurement did not finish"}
    t["climb"] = {"points": t["points"], "end_minutes": {side: t["elapsed"] for side in NAME}, "end_tokens": t["end_tokens"], "eager": t["eager"], "budget": t["budget"],
                  "unit": t["unit"], "band": "", "marks": [], "line": COUNTS, "line_word": "best so far among the measurements that count", "word": t["word"], "tip": TIP_WORD,
                  "now": t["elapsed"] if t["start"] and not t["done"] else None, "starts": K["starts"], "behind": {},
                  "legend": [("pass", "a measurement that counts: its state passes every check"),
                             ("recorded", "a measurement that counts" + (" so far (its state's checks have not all run yet)" if waiting else " so far (every recorded state is checked again after the deadline)")),
                             ("fail", "counts for nothing: its state fails a check"), ("struck", "counts for nothing: struck, its source fails a test of its side"),
                             ("refused", "counts for nothing: wrong outputs or a failed probe when it was measured")]}
    return t


def behind_of(t, xkey, word):
    """The curves of an earlier climb's task T as the thin lines behind a later climb's chart against XKEY: per
    compiler the points its line is drawn through and where the line ends. WORD: what the legend calls them."""
    sides = [side for side in NAME if any(p["qps"] and p["state"] in COUNTS for p in t["points"][side]) and (xkey == "minutes" or t["tokens_read"][side])]
    ends = t["climb"]["end_minutes"] if xkey == "minutes" else t["end_tokens"]
    return {"sides": sides, "points": t["points"], "end": ends, "line": COUNTS, "word": word} if t["charted"] and sides else None


K4 = climb_of(4, "fourth", H4, f"{H4}/report")
K5 = climb_of(OWN_N, ORDINAL[OWN_N], H, HERE, starts_of(OWN_N))
CLIMBS = [(K4, [task_of(K4, task) for task in K4["tasks"]]), (K5, [task_of(K5, task) for task in K5["tasks"]])]  # the climbs of this layout with their tasks, the oldest first
for n in range(OWN_N + 1, LATEST + 1):  # a climb after the fifth: the fifth's layout, in its own directory, with the tasks its tasks.json lists
    K = climb_of(n, ORDINAL[n], ROOTS[n], f"{ROOTS[n]}/report", starts_of(n))
    K["fresh"] = set(K["tasks"]) - set(CLIMBS[-1][0]["tasks"])
    CLIMBS.append((K, [task_of(K, task) for task in K["tasks"]]))
FOURTH, FIFTH = CLIMBS[0][1], CLIMBS[1][1]
ANY4 = any(t["charted"] for t in FOURTH)
for t in FOURTH:
    t["drawn"] = t["charted"]
for (K, tasks), (_, before) in zip(CLIMBS[1:], CLIMBS):  # the same task of the climb before: its curves behind this climb's, its rows next to the reference rows
    for t in tasks:
        earlier = t["earlier"] = next((e for e in before if e["task"] == t["task"]), None)
        if earlier and earlier["unit"] == t["unit"]:
            t["climb"]["behind"] = {xkey: behind_of(earlier, xkey, f"{K['before']} climb") for xkey in ("minutes", "tokens_m")}
        t["drawn"] = bool(any(p["qps"] for side in NAME for p in t["points"][side]) or any(t["climb"]["behind"].values()))  # a row of its own, or the earlier climb's curves
KNEW, NEW = CLIMBS[-1]  # the latest climb, whatever it has so far
KTOP, TOP_TASKS = next(((K, tasks) for K, tasks in reversed(CLIMBS) if any(t["drawn"] for t in tasks)), (None, []))  # the latest climb with something to draw
TOP_CLIMB = KTOP["word"] if KTOP else "third"  # the climb whose charts stand at the top of the page


def task_state(t):
    if not t["exists"] or not (t["quick"] or any(t["points"][side] for side in NAME) or os.path.exists(f"{t['dir']}/TASK.md")):
        return "not prepared yet"
    if not t["start"]:
        return "prepared, not started" + ("" if t["ready"] else "; its starting measurements are still to be taken")
    if not t["done"]:
        return f"under way: {t['elapsed']:.0f} of {t['budget']:.0f} minutes, {t['budget'] - t['elapsed']:.0f} left"
    checks = ("every recorded state has been checked" if t["checked"] else "its recorded states are being checked" if t["verdicts"]
              else "the checks of its recorded states have not run yet")
    return f"finished: {t['budget']:.0f} minutes per agent; {checks}"


def short_state(t):
    """A task's state in a few words, for the two lines under the title."""
    state = task_state(t)
    return (f"under way, {t['elapsed']:.0f} of {t['budget']:.0f} min" if state.startswith("under way") else "finished" if state.startswith("finished")
            else "not started" if state.startswith("prepared") else "not prepared yet")


# ---------------------------------------------------------------- the chart
def nice_step(span, target=6):
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag * 1.0001)


def diamond(x, y, c, r=6.5):
    return (f'<path d="M{x:.1f},{y-r:.1f} L{x+r:.1f},{y:.1f} L{x:.1f},{y+r:.1f} L{x-r:.1f},{y:.1f} Z" fill="var({c})" stroke="var(--surface)" '
            f'stroke-width="2" stroke-linejoin="round" pointer-events="none"/>')


def shape_of(shape, x, y, r, fill, stroke="", width=0.0, cls=""):
    """A circle of radius R or a square of the same area's size, as one SVG element."""
    paint = (f' class="{cls}"' if cls else "") + f' fill="{fill}"' + (f' stroke="{stroke}" stroke-width="{width}"' if stroke else "") + ' pointer-events="none"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}"{paint}/>'
    s = r * 0.89  # half the side of the square with the circle's area
    return f'<rect x="{x-s:.1f}" y="{y-s:.1f}" width="{2*s:.1f}" height="{2*s:.1f}" rx="1.2"{paint}/>'


def marker(side, x, y, state, c):
    """The mark of one measurement. The shape is the compiler's (torch.compile a circle, torch.vm a square); filled:
    it counts; hollow: its state does not pass; hollow and struck through: struck; small and gray: refused."""
    shape = SHAPE[side]
    if state == "refused":
        return shape_of(shape, x, y, 3, "var(--surface)", "var(--muted)", 1.5)
    if state == "fail":
        return shape_of(shape, x, y, 4, "var(--surface)", f"var({c})", 2)
    if state == "struck":
        strike = f"M{x-7:.1f},{y+7:.1f} L{x+7:.1f},{y-7:.1f}"
        return (f'<path d="{strike}" stroke="var(--surface)" stroke-width="5" stroke-linecap="round" fill="none" pointer-events="none"/>'
                + shape_of(shape, x, y, 4, "var(--surface)", f"var({c})", 2)
                + f'<path d="{strike}" stroke="var({c})" stroke-width="1.5" stroke-linecap="round" fill="none" pointer-events="none"/>')
    return shape_of(shape, x, y, 4.5, f"var({c})", cls="dot")


THIN = 'fill="none" stroke-width="1.25" stroke-opacity="0.6" stroke-linejoin="round" stroke-linecap="round" pointer-events="none"'  # an earlier climb's line behind a later climb's


def spread_up(ys, low, gap=15):
    """C._spread, with nothing under LOW: what would be is pushed up, in its order."""
    out, limit = C._spread(ys, gap=gap), low
    for i in sorted(range(len(out)), key=lambda i: -out[i]):
        out[i] = min(out[i], limit)
        limit = out[i] - gap
    return out


def climb_chart(climb, xkey, xlab, xfmt, sides=("tc", "vm"), w=860, h=None):
    """Throughput against what the agent had spent: one step line per compiler (its best so far among the states
    CLIMB["line"]), a mark at every official measurement, eager as a dashed reference line and, for a climb that has
    them, the engine's reference measurements before the climb as diamonds on the line x = 0, named in a band to its
    left. A climb whose sides have several rows before the start (CLIMB["starts"]) has those named in that band, and
    the mark of each after the first ringed: a line rises to it on x = 0. CLIMB["behind"][XKEY]: an earlier climb's
    lines, drawn thin behind this climb's. One y axis, from zero, in the task's unit. Returns the SVG and the rows
    of its table view."""
    marks = climb.get("marks") or []
    points, eager, unit, word = climb["points"], climb["eager"], climb["unit"], climb["word"]
    end_x = {side: (climb["end_minutes"] if xkey == "minutes" else climb["end_tokens"]).get(side) for side in sides}
    drawn = {side: sorted((p for p in points[side] if p["qps"] and p[xkey] is not None), key=lambda p: p[xkey]) for side in sides}
    starts = [(side, p) for side in sides for p in drawn[side] if p.get("start")] if climb.get("starts") else []
    back = (climb.get("behind") or {}).get(xkey)
    thin = {side: sorted((p for p in back["points"][side] if p["qps"] and p[xkey] is not None and (p["state"] in back["line"] or anchors(p))), key=lambda p: p[xkey]) for side in back["sides"]} if back else {}
    L, G, R, T, B = 52, 200 if marks else 236 if starts else 0, 148, 34, 40  # G: the band of names to the left of x = 0
    h = h or (450 if marks else 380)
    x0 = L + G
    pw, ph = w - x0 - R, h - T - B
    xs = [p[xkey] for side in sides for p in drawn[side]] + [v for v in end_x.values() if v is not None] + [0.0]
    xs += [p[xkey] for side in thin for p in thin[side]] + [back["end"].get(side) or 0.0 for side in thin]
    if xkey == "minutes":
        xmax = climb["budget"] if max(xs) <= climb["budget"] * 1.02 else max(xs)
        xstep = 60 if xmax > 200 else 30
        xmax = max(xmax, xstep)
    else:
        xstep = nice_step(max(max(xs), 0.3))
        xmax = math.ceil(max(max(xs), 1e-9) / xstep) * xstep
    top = max([p["qps"] for side in sides for p in drawn[side]] + [p["qps"] for side in thin for p in thin[side]] + [m[2] for m in marks] + ([eager] if eager else []), default=1.0)
    ystep = nice_step(top * 1.03, target=7)
    ymax = math.ceil(top * 1.03 / ystep) * ystep
    tick = (lambda v: f"{v:,.0f}") if ystep == int(ystep) else (lambda v: f"{v:,.1f}")
    X = lambda v: x0 + pw * min(v, xmax) / xmax
    Y = lambda v: T + ph * (1 - v / ymax)

    def steps(counted, end, at):
        """The step line of the best so far through COUNTED (AT: where a point is on the x axis), drawn on to END:
        its path, where it ends and at what level."""
        path, level, stands = [], None, None  # LEVEL: the best so far among what counts; STANDS: where the line is (at a failing start row: that row's own level)
        for p in counted:
            new = p["qps"] if anchors(p) else max(level or 0, p["qps"])
            if stands is None:
                path.append(f"M{at(p):.1f},{Y(new):.1f}")
            elif new != stands:
                path.append(f"L{at(p):.1f},{Y(stands):.1f} L{at(p):.1f},{Y(new):.1f}")
            stands, level = new, level if anchors(p) else new
        if level is None:
            return None  # nothing that counts: no line (a failing start row is no best)
        if stands != level:  # a failing start row with nothing that counts behind it: back to the best that counts, where that row is
            path.append(f"L{at(counted[-1]):.1f},{Y(level):.1f}")
        last_x = X(max(end or 0.0, counted[-1][xkey]))
        return " ".join(path) + f" L{last_x:.1f},{Y(level):.1f}", (last_x, Y(level)), level

    o, rows = [], []
    for i in range(int(round(ymax / ystep)) + 1):
        o.append(f'<line class="grid" x1="{L}" x2="{x0+pw}" y1="{Y(i * ystep):.1f}" y2="{Y(i * ystep):.1f}"/>')
        o.append(f'<text x="{L-6}" y="{Y(i * ystep)+4:.1f}" text-anchor="end">{tick(i * ystep)}</text>')
    for i in range(int(xmax / xstep + 1e-6) + 1):
        o.append(f'<text x="{X(i * xstep):.1f}" y="{T+ph+16}" text-anchor="middle">{xfmt(i * xstep)}</text>')
    o.append(f'<line class="axis" x1="{L}" x2="{x0+pw}" y1="{T+ph}" y2="{T+ph}"/>')
    o.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{T-6}" y2="{T+ph}"/>')
    o.append(f'<text x="{x0+pw/2:.1f}" y="{h-4}" text-anchor="middle" class="lab">{esc(xlab)}</text>')
    o.append(f'<text x="6" y="{T-14}" class="lab">{esc(unit)}</text>')
    if marks or starts:
        o.append(f'<text x="{x0-10}" y="{T-14}" text-anchor="end" class="lab">{esc(climb["marks_label"] if marks else "taken before the start")}</text>')
    if climb.get("band"):
        o.append(f'<text x="{x0+8}" y="{T-14}" class="lab">{esc(climb["band"])}</text>')
    now = climb.get("now") if xkey == "minutes" else None
    if now is not None:  # a climb under way: where it is now
        o.append(f'<line class="axis" x1="{X(now):.1f}" x2="{X(now):.1f}" y1="{T-6}" y2="{T+ph}"/>')
        o.append(f'<text x="{min(max(X(now), x0 + 44 if G else L + 92), x0 + pw):.1f}" y="{T-14}" text-anchor="middle" class="lab">now, {now:.0f} min</text>')
    ends = []  # where each compiler's line ends, with its name and its level
    if eager:
        o.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(eager):.1f}" y2="{Y(eager):.1f}" stroke="var(--base)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    for side in thin:  # the earlier climb's lines: thin, behind everything of this climb, a small open mark where each ends
        made = steps(thin[side], back["end"].get(side), lambda p: X(p[xkey]))
        if made:
            path, (ex, ey), level = made
            tip = {"t": f"the {back['word']}: {NAME[side]}", "r": [{"c": COLOR[side], "n": f"{unit}, its best that counts", "v": fq(level)}]}
            o.append(f'<path d="{path}" stroke="var({COLOR[side]})" {THIN}/>')
            o.append(f'<circle class="hit" cx="{ex:.1f}" cy="{ey:.1f}" r="9" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
            o.append(shape_of(SHAPE[side], ex, ey, 3, "var(--surface)", f"var({COLOR[side]})", 1.25))
    # Lines that rise on x = 0, from a side's first row before the start to its next, stand side by side there.
    dodge = {side: 3.0 * (i - (len(sides) - 1) / 2) if starts else 0.0 for i, side in enumerate(sides)}
    for side in sides:
        c = COLOR[side]
        made = steps([p for p in drawn[side] if p["state"] in climb["line"] or anchors(p)], end_x[side], lambda p: X(p[xkey]) + (dodge[side] if p.get("start") else 0.0))
        if made:
            o.append(f'<path class="ln" d="{made[0]}" stroke="var({c})"/>')
            if not starts or made[1][0] > x0 + 1:  # a line that has not left x = 0 is named in the band already
                ends.append((made[1], NAME[side], fq(made[2])))
    for side in sides:
        c = COLOR[side]
        for p in drawn[side]:
            cx, cy = X(p[xkey]), Y(p["qps"])
            spent = [{"n": "agent time", "v": f"{p['minutes']:.0f} min"}]
            if p["tokens_m"] is not None:
                spent.append({"n": "agent tokens", "v": f"{p['tokens_m']:.1f} M"})
            tip = {"t": f"{NAME[side]}: {p['label']}", "r": [{"c": c, "n": unit, "v": fq(p["qps"])}, *spent, {"n": "state", "v": climb.get("tip", word)[p["state"]]}]}
            if p.get("also"):
                tip["r"].insert(1, {"n": p["also"][0], "v": p["also"][1]})
            if p.get("why"):
                tip["r"].append({"n": "found", "v": clean(p["why"], 110 if marks else 64)})
            if p.get("extra"):
                tip["r"].append({"n": "unannounced probes", "v": clean(p["extra"], 90)})
            o.append(f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="11" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
            o.append(marker(side, cx, cy, p["state"], c))
            if p.get("start") == "prior":  # the side's second row before the start: where it stands at x = 0
                o.append(shape_of(SHAPE[side], cx, cy, 8.5, "none", f"var({c})", 1.5))
            rows.append([NAME[side], f"<span>{esc(p['label'])}</span>", f"{p['minutes']:.0f}", "" if p["tokens_m"] is None else f"{p['tokens_m']:.1f}",
                         "" if p.get("output_k") is None else f"{p['output_k']:.0f}", fq(p["qps"]),
                         f"<span>{esc('struck' if p['state'] == 'struck' and p.get('why') else word[p['state']])}" + (f": {esc(p['why'])}" if p.get("why") else "") + "</span>",
                         f"<span>{esc(p.get('extra') or '')}</span>"])
    # The rows before the start: named in the band to the left of x = 0, no name under the x axis.
    label_y = spread_up([Y(p["qps"]) for _, p in starts], T + ph - 4)
    for (side, p), y in zip(starts, label_y):
        if abs(y - Y(p["qps"])) > 3:
            o.append(f'<line class="axis" x1="{x0-16}" y1="{y:.1f}" x2="{x0-11}" y2="{Y(p["qps"]):.1f}"/>')
        o.append(f'<text class="lab gut" x="{x0-18}" y="{y+4:.1f}" text-anchor="end">{esc(NAME[side])}, {esc(climb["starts"][p["start"]][0])} <tspan class="val">{fq(p["qps"])}</tspan></text>')
    # The engine before the climb: diamonds on the line x = 0, named in the band to its left.
    label_y = C._spread([Y(q) for _, _, q, _ in marks], gap=15)
    for (name, label, q, side), y in zip(marks, label_y):
        c = COLOR[side] if side else "--base"
        r = base[name]
        tip = {"t": f"{climb['marks_word']}: {label}", "r": [{"c": c, "n": f"{unit}, median", "v": fq(q)}, {"n": "processes", "v": str(r.get("n", 3))},
                                                             {"n": "spread", "v": f"{100 * (r.get('spread') or 0):.1f}%"}]}
        if abs(y - Y(q)) > 3:
            o.append(f'<line class="axis" x1="{x0-12}" y1="{y:.1f}" x2="{x0-7}" y2="{Y(q):.1f}"/>')
        o.append(f'<text class="lab gut" x="{x0-14}" y="{y+4:.1f}" text-anchor="end">{esc(label)} <tspan class="val">{fq(q)}</tspan></text>')
        o.append(f'<circle class="hit" cx="{x0}" cy="{Y(q):.1f}" r="10" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
        o.append(diamond(x0, Y(q), c))
        rows.append([NAME.get(side, "eager"), f"the engine {climb['marks_word']}: {label}", "0", "0", "0", fq(q), "reference measurement of that day", ""])
    # Direct labels at the lines' ends. While a climb is under way the plot to the right of the ends is empty, and
    # the labels sit next to them; otherwise they sit in the right margin, where eager's label always is.
    edge = x0 + pw
    far = max((pt[0] for pt, _, _ in ends), default=edge)
    inside = far + 125 <= edge  # room for a label before eager's begins
    groups = [(far + 8 if inside else edge + 8, ends, "lab gut" if inside else "lab")]
    if eager:
        groups[0][1].append(((edge, Y(eager)), "eager", fq(eager))) if not inside else groups.append((edge + 8, [((edge, Y(eager)), "eager", fq(eager))], "lab"))
    for lx, group, cls in groups:
        ys = C._spread([e[0][1] for e in group], gap=15)
        for (pt, name, value), y in zip(group, ys):
            if abs(pt[0] + 8 - lx) > 2 or abs(y - pt[1]) > 3:
                o.append(f'<line class="axis" x1="{pt[0]+6:.1f}" y1="{pt[1]:.1f}" x2="{lx-2:.1f}" y2="{y:.1f}"/>')
            o.append(f'<text class="{cls}" x="{lx:.1f}" y="{y+4:.1f}">{esc(name)} <tspan class="val">{value}</tspan></text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(unit)} against {esc(xlab)}">' + "".join(o) + "</svg>", rows


def mark(kind, c="var(--ink2)"):
    """A legend's key for a kind of mark, in both compilers' shapes."""
    def pair(r, fill, stroke="", width=0.0):
        return shape_of("circle", 7, 7, r, fill, stroke, width) + shape_of("square", 21, 7, r, fill, stroke, width)

    strike = "".join(f'<path d="M{x-6.5},13.5 L{x+6.5},0.5" stroke="{c}" stroke-width="1.5" stroke-linecap="round"/>' for x in (7, 21))
    inner = {"pass": pair(4.5, c), "recorded": pair(4.5, c), "fail": pair(4, "none", c, 2), "struck": pair(4, "none", c, 2) + strike,
             "refused": pair(3, "none", "var(--muted)", 1.5), "ring": pair(2.6, c) + pair(6, "none", c, 1.3),
             "diamond": f'<path d="M7,1.5 L12.5,7 L7,12.5 L1.5,7 Z" fill="{c}"/>'}[kind]
    width = 14 if kind == "diamond" else 28
    return f'<svg width="{width}" height="14" style="width:{width}px;display:inline">{inner}</svg>'


def swatch(c, side=None, dashed=False, thin=False):
    """A legend's key for a line: the line, with its compiler's mark on it. THIN: an earlier climb's line, with the
    open mark it ends in."""
    dash = ' stroke-dasharray="5 3"' if dashed else ""
    if thin:
        return (f'<svg width="30" height="12" style="width:30px;display:inline"><path d="M1,6 L25,6" stroke="var({c})" {THIN}/>'
                + shape_of(SHAPE[side], 25, 6, 3, "var(--surface)", f"var({c})", 1.25) + "</svg>")
    on = shape_of(SHAPE[side], 15, 6, 4, f"var({c})", "var(--surface)", 1.5) if side else ""
    return f'<svg width="30" height="12" style="width:30px;display:inline"><line x1="1" x2="29" y1="6" y2="6" stroke="var({c})" stroke-width="2" stroke-linecap="round"{dash}/>{on}</svg>'


def legend(climb, sides=("tc", "vm"), xkey="minutes"):
    states = {p["state"] for side in sides for p in climb["points"][side] if p["qps"]}
    items = [f'<span>{swatch(COLOR[side], side)}{NAME[side]}, {esc(climb["line_word"])}</span>' for side in sides]
    back = (climb.get("behind") or {}).get(xkey)
    if back:
        items += [f'<span>{swatch(COLOR[side], side, thin=True)}{NAME[side]}, {esc(back["word"])}</span>' for side in back["sides"]]
    if climb["eager"]:
        items.append(f'<span>{swatch("--base", dashed=True)}eager</span>')
    began = "; one taken before the start is still where its side's line begins" if any(anchors(p) for side in sides for p in climb["points"][side]) else ""
    items += [f'<span>{mark(state)}{esc(text + (began if state == "fail" else ""))}</span>' for state, text in climb["legend"] if state in states]
    if climb.get("starts") and any(p.get("start") == "prior" and p["qps"] for side in sides for p in climb["points"][side]):
        items.append(f'<span>{mark("ring")}{esc(climb["starts"]["prior"][2])}</span>')
    if climb.get("marks"):
        items.append(f'<span>{mark("diamond")}the engine {esc(climb["marks_word"])}, measured the same day</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


LIGHT = re.search(r":root \{ color-scheme: light dark;(.*?)\}", C.CSS, re.S).group(1)


def standalone(svg):
    """The chart as a file of its own: the page's light colours and the chart rules inside the SVG."""
    rules = "\n".join(line for line in C.CSS.split("\n") if line.startswith("svg "))
    style = f"<style>:root {{{LIGHT}}}\n{rules}\nsvg text.gut {{ paint-order:stroke; stroke:var(--surface); stroke-width:4px; stroke-linejoin:round; }}</style>"
    svg = re.sub(r' data-tip="[^"]*"', "", svg).replace(' tabindex="0"', "")
    return svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" style="background:#fcfcfb" ', 1).replace('">', '">' + style, 1)


FILES, FIGURES = {}, {}  # the charts as files of their own: results/NAME.svg, and the figure each is on the page


def figure(name, title, cap, svg, around):
    """A chart as a figure of the page (AROUND: its legend and its table view), and as results/NAME.svg."""
    FILES[f"{name}.svg"] = standalone(svg)
    FIGURES[name] = "fig-" + re.sub(r"\W", "-", name)
    return C.figure(title, cap, around[0] + svg + around[1]).replace("<figure>", f'<figure id="{FIGURES[name]}">', 1)


# ---------------------------------------------------------------- the text
def num(v, missing="not measured"):
    return missing if v is None else f"{v:,.0f}"


def para(text):
    return f"<p>{text}</p>"


def items(values):
    return "<ul>" + "".join(f"<li>{esc(v)}</li>" for v in values) + "</ul>"


def table(header, rows, num_from=1):
    return C.table(header, rows, num_from=num_from)


def link(path, text):
    """A link to a file of the fourth or fifth climb's published code or results, when the file is there to be published."""
    return f'<a href="{path}">{text}</a>' if path in PUBLISHED else text


def measured(t):
    """What a task measures, in its own words: the first paragraph of its TASK.md without the sentences that name
    places on this machine."""
    try:
        text = open(f"{t['dir']}/TASK.md").read()
    except OSError:
        return ""
    m = re.search(r"What is measured:\s*(.*?)(?:\n\s*\n|\Z)", text, re.S)
    if not m:
        return ""
    sentences = [s for s in re.split(r"(?<=[.])\s+(?=[A-Z])", " ".join(m.group(1).split())) if "/home/" not in s and "/tmp/" not in s]
    return re.sub(r"`([^`]*)`", r"<code>\1</code>", esc(" ".join(sentences)))


def headline(K, t):
    """What a task has reached, in one sentence next to its state; of a climb that measures it, also without the
    synchronization."""
    unit, eager = t["unit"], f"; eager {fq(t['eager'])}" if t["eager"] else ""
    sides = [side for side in NAME if t["first"][side]]
    if not sides:
        return ""
    if not t["charted"]:
        if not any(t["prior"].values()):
            return " Where each side starts: " + ", ".join(f"<code>{NAME[s]}</code> {fq(t['first'][s])}" for s in sides) + f" {esc(unit)}{eager}."
        began = lambda s: fq(t["first"][s]) + (f" with the dashboard's configuration and {fq(t['prior'][s])} with its final state of the {K['before']} climb" if t["prior"][s] else "")
        return f" Where each side starts, in {esc(unit)}: " + "; ".join(f"<code>{NAME[s]}</code> {began(s)}" for s in sides) + f"{eager}."
    word = "The result" if t["done"] and t["checked"] else "Best that counts so far"
    start = lambda s: t["prior"][s] or t["first"][s]  # where the side stood at minute 0
    origin = lambda s: f" at the start, {fq(t['first'][s])} with the dashboard's configuration" if t["prior"][s] else ""
    reached = ", ".join(f"<code>{NAME[s]}</code> <b>{fq(t['best'][s]) if t['best'][s] else 'nothing'}</b> "
                        + ("(its starting row)" if t["best"][s] == start(s) and not t["prior"][s] else f"(from {fq(start(s))}{origin(s)})") for s in sides)
    both = [s for s in sides if t["best_unsynced"][s]] if K["unsynced"] else []
    without = (" Without the synchronization: " + ", ".join(f"<code>{NAME[s]}</code> {fq(t['best_unsynced'][s])}" for s in both)
               + (f"; eager {fq(t['eager_unsynced'])}" if t["eager_unsynced"] else "") + ".") if both else ""
    return f" {word}: {reached} {esc(unit)}{eager}.{without}"


def side_table(K, t, side):
    """One side's official measurements of one task: time, what the agent had spent, throughput (in a climb that
    measures both: with the synchronization after every call and without it), whether the row counts and why not,
    what the unannounced probes found (once they have run), the agent's note, and before the note what the page
    calls a row taken before the start."""
    points, unit, probed, two = t["points"][side], t["unit"], bool(t["unannounced"]), K["unsynced"]
    header = ["UTC", "minutes", "tokens, millions", *([f"{unit}, synced", f"{unit}, unsynced"] if two else [unit]), "counts?", *(["unannounced probes"] if probed else []), "the agent's note"]
    nums = 5 if two else 4  # the columns of numbers stand between the time and "counts?"
    rows = []
    for p in points:
        counts = COUNT_WORD[p["state"]] + (f" ({p['why']})" if p["why"] else "")
        named = f"<b>{esc(K['starts'][p['start']][1])}</b> " if p["start"] else ""
        rows.append([esc(p["utc"][11:16]), f"{p['minutes']:.0f}", "" if p["tokens_m"] is None else f"{p['tokens_m']:.1f}", fq(p["qps"]) if p["qps"] else "failed",
                     *([fq(p["unsynced"]) if p["unsynced"] else "failed" if not p["qps"] else ""] if two else []), esc(counts), *([esc(p["extra"])] if probed else []), named + esc(p["note"])])
    head = "".join(f'<th{" class=num" if 0 < i < nums else ""}>{esc(c)}</th>' for i, c in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td{" class=num" if 0 < i < nums else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    n, counting = len(points), sum(p["state"] in COUNTS for p in points)
    reached = f"; best that counts: {fq(t['best'][side])} {esc(unit)}" + (f", best unsynced: {fq(t['best_unsynced'][side])}" if two and t["best_unsynced"][side] else "") if t["best"][side] else ""
    unread = "; its token counts have not been read for this update" if t["start"] and not t["tokens_read"][side] else ""
    title = f'<h4 class="side">{swatch(COLOR[side], side)}{NAME[side]}: {n} official measurement{"s" if n != 1 else ""}, {counting} count{"s" if counting == 1 else ""}{reached}{unread}</h4>'
    shares = {(False, False): (7, 8, 9, 9, 27, 40), (False, True): (7, 8, 9, 9, 22, 18, 27), (True, False): (7, 8, 9, 10, 10, 21, 35), (True, True): (7, 8, 9, 10, 10, 17, 15, 24)}[two, probed]
    widths = "".join(f'<col style="width:{v}%">' for v in shares)  # the same columns in both sides' tables
    return title + f'<div class="scroll"><table class="small"><colgroup>{widths}</colgroup><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def nothing_yet(K, t):
    """What a task's charts say first while the climb K has no measurement after its start to chart for it."""
    if t["start"]:
        return ""
    if any(p["qps"] for side in NAME for p in t["points"][side]):
        return f"<b>The {K['word']} climb has not started on this task: so far it has the rows taken before the start, the marks on the line x = 0.</b> "
    return f"<b>The {K['word']} climb has not started on this task and has no measurement of it yet.</b> "


def reference_table(K, t):
    """Under a task's chart without the synchronization: the earlier climb's final states measured again through
    this climb's bench, both ways, and next to each what the earlier climb recorded for that state."""
    rows, earlier = [], t.get("earlier")
    share = lambda v: "" if v is None else f"{100 * v:.1f}%"
    for side in NAME:
        r = t["reference"].get(side)
        if not r:
            continue
        then = earlier["points"][side] if earlier else []
        rows.append([f"<code>{NAME[side]}</code>", fq(r["qps"]) if r.get("qps") else "failed", share(r.get("spread")), fq(r["qps_unsynced"]) if r.get("qps_unsynced") else "failed",
                     share(r.get("spread_unsynced")), fq(then[r["row"]]["qps"]) if r["row"] < len(then) and then[r["row"]]["qps"] else ""])
    if not rows:
        return ""
    header = ["final state of", f"{t['unit']}, synced", "spread", f"{t['unit']}, unsynced", "spread", f"as the {K['before']} climb recorded it"]
    last = all(r["row"] + 1 >= len(earlier["points"][side]) for side, r in t["reference"].items()) if earlier else True  # each is the last row of the earlier climb's log
    which = "last recorded state" if last else "best state that counts"
    return (f'<div class="ref"><p class="cap"><b>The {K["before"]} climb\'s final states, measured the same two ways.</b> Each side\'s {which} of the {K["before"]} climb, on the '
            f"{K['before']} climb's build, through this climb's bench: with a synchronization after every call (synced), and back to back with one per block (unsynced). "
            "<i>Spread</i> is the largest minus the smallest of a row's processes over their median.</p>" + C.table(header, rows, num_from=1) + "</div>")


def unsynced_figure(K, t, having):
    """A task's throughput without the synchronization against minutes, both compilers (the earlier climb did not
    take this number: nothing is behind), and under the chart the reference table."""
    points = {side: [{**p, "qps": p["unsynced"], "also": ("with the synchronization", fq(p["qps"]))} for p in t["points"][side] if p["qps"] and p["unsynced"]] for side in NAME}
    sides, ref, name = tuple(side for side in having if points[side]), reference_table(K, t), f"{K['run']}/{t['task']}_unsynced"
    title = f"The {K['word']} climb, {t['name']}: throughput without the synchronization, against the agent's minutes"
    what = ("the same calls made back to back, the caller synchronizing with the GPU once per block and keeping every result until then, where the charts above have a "
            "synchronization after every call. It is how a caller that does not wait for each result sees the compiled model")
    if not sides:
        if not ref:
            return para(f"<i>The chart of {esc(t['name'])} without the synchronization ({what}) is drawn from the {K['word']} climb's first measurement.</i>")
        cap = f"<b>The {K['word']} climb has no measurement of this task yet</b>, so there is no chart here: it will show {what}."
        return C.figure(title, cap, ref).replace("<figure>", '<figure id="fig-' + re.sub(r"\W", "-", name) + '">', 1)
    climb = {**t["climb"], "points": points, "eager": t["eager_unsynced"], "behind": {}, "line_word": "best so far without the synchronization, among the measurements that count"}
    svg, _ = climb_chart(climb, "minutes", "minutes since the agents started", lambda v: f"{v:g}", sides=sides)
    took = bool(t.get("earlier") and any(t["earlier"]["best_unsynced"].values()))  # whether the climb before took this number too
    thin = f"The {K['before']} climb did not have this task, so no thin lines here." if not t.get("earlier") else (
            ("No thin lines here" if took else f"The {K['before']} climb did not take this number, so no thin lines here")
            + ("." if not ref else f"; the {K['before']} climb's final states measured this way are in the table under the chart." if took
               else "; its final states measured this way are in the table under the chart."))
    cap = (f"{nothing_yet(K, t)}The second number of every official measurement: {what}. A line is its compiler's best so far among the measurements that count, and "
           f"eager is timed the same way. {thin} <a href=\"#{K['id']}-{t['task']}\">The tables</a> have both numbers of every row.")
    return figure(name, title, cap, svg, (legend(climb, sides), ref))


def task_figures(K, t):
    """A task of the climb K: throughput against minutes, then against tokens, with an earlier climb's curves thin
    behind when the climb has them; and of a climb that takes it, the throughput without the synchronization."""
    task, unit, climb, word = t["task"], t["unit"], t["climb"], K["word"]
    what = "Images" if unit == "images/s" else "Decoded tokens" if unit == "tokens/s" else unit[:-2].capitalize() if unit.endswith("/s") else unit
    having = tuple(side for side in NAME if any(p["qps"] for p in t["points"][side]))  # a side without a row yet has no curve and no key
    ringed = any(p["start"] == "prior" for side in having for p in t["points"][side])
    twice = ((" At minute 0 each compiler has two marks, named on the left: the dashboard's configuration, where its curve begins, and, ringed, its own final state "
              f"of the {K['before']} climb on this climb's build, where it starts.") if ringed else
             (" The mark at minute 0, named on the left, is the stock configuration on the model as it is written, where the curve begins."
              if all(p["state"] in COUNTS for side in having for p in t["points"][side] if p["start"]) else  # a start row that fails a check: its line still begins there
              " The mark at minute 0, named on the left, is the stock configuration on the model as it is written, where the curve begins. Where that mark is hollow the "
              "state fails a check and counts for nothing: the line still begins there, to show where the side began.") if "prior" not in K["starts"] else
             " The mark at minute 0, named on the left, is the dashboard's configuration, where the curve begins.") if K["starts"] and having else ""
    thin = lambda xkey: f" The thin lines are the {climb['behind'][xkey]['word']}'s curves." if climb["behind"].get(xkey) else ""
    rows = f" Hover over a mark for what it is; <a href=\"#{K['id']}-{task}\">the tables</a> have every row." if having else ""
    svg, _ = climb_chart(climb, "minutes", "minutes since the agents started", lambda v: f"{v:g}", sides=having)
    back = climb["behind"].get("minutes")
    alone = (f"{nothing_yet(K, t)}The thin lines are the {back['word']}'s curves, on the axes the {word} climb's will be drawn on: {what.lower()} per second (y) against the "
             "minutes since the two agents started (x), each compiler's best so far among the measurements that count.") if back and not having else ""  # no row of its own yet
    out = [figure(f"{K['run']}/{task}_by_time", f"The {word} climb, {t['name']}: throughput against the agent's minutes", alone or
                  f"{nothing_yet(K, t)}{what} per second (y) against the minutes since the two agents started (x), <code>torch.compile</code> and <code>torch.vm</code>. Each mark is an "
                  f"official measurement, the median of three fresh processes; a line is its compiler's best so far among the measurements that count.{twice}{thin('minutes')}{rows}",
                  svg, (legend(climb, having, "minutes"), ""))]
    sides = tuple(side for side in having if t["tokens_read"][side] or not t["start"])  # before the start every row is at zero tokens
    missing = [NAME[side] for side in having if side not in sides]
    if sides or (climb["behind"].get("tokens_m") and not having):
        svg, _ = climb_chart(climb, "tokens_m", "tokens the agent had spent, millions (input, cached input and output together)", lambda v: f"{v:g}", sides=sides)
        absent = f" <b>The token counts of the {missing[0]} agent have not been read for this update, so its curve is not on this chart.</b>" if missing else ""
        same = "The same measurements" if having else "The same curves"
        out.append(figure(f"{K['run']}/{task}_by_tokens", f"The {word} climb, {t['name']}: throughput against the agent's tokens",
                          f"{nothing_yet(K, t)}{same} against all the tokens the agent's model had processed when the measurement was taken (x).{absent}{thin('tokens_m') if having else ''}",
                          svg, (legend(climb, sides, "tokens_m"), "")))
    else:
        out.append(para(f"<i>The chart of {esc(t['name'])} against tokens is not drawn in this update: the agents' token counts have not been read yet. "
                        "The chart against minutes has every measurement.</i>"))
    if K["unsynced"]:
        out.append(unsynced_figure(K, t, having))
    return out


def task_tables(K, t):
    """A task of the climb K that has rows, under the climb's heading: one table per side, and before them what the
    probes that were not announced are."""
    out = [f'<h3 id="{K["id"]}-{t["task"]}">{esc(t["name"])}: every official measurement</h3>']
    un = t["unannounced"]
    if un:
        n = len(un["probes"])
        names = (": " + "; ".join(esc(name) for name in un["probes"])) if n else ""
        out.append(para(f"<b>Probes that were not announced.</b> After the deadline, {n if n else 'further'} probe{'s' if n != 1 else ''} that the agents were not told about "
                        f"{'were' if n != 1 else 'was'} run on every recorded state{names}. They inform and do not strike: whether a state counts is decided by the "
                        "announced checks alone, and what these probes found is given for each state in the tables." + (f" {esc(un['note'])}" if un["note"] else "")))
    out += [side_table(K, t, side) for side in NAME if t["points"][side]]
    return "".join(out)


def top_charts():
    """The charts under the latest climb's heading, and those folded under them: of the latest climb with something
    to draw, task by task, the throughput against minutes and against tokens (a task that has nothing of its own
    yet with the curves of the climb before it alone), and apart from them its charts without the synchronization.
    While no climb of this layout has anything to draw, the third climb's two charts."""
    if not KTOP:
        return "".join(third_figures()), ""
    first, more = [], []
    for t in TOP_TASKS:
        figures = task_figures(KTOP, t) if t["drawn"] else [para(f"<i>{esc(t['name'])}: the {KTOP['word']} climb has nothing to chart yet.</i>")]
        first += figures[:2]
        more += figures[2:]
    return "".join(first), "".join(more)


def lead():
    """The line under the title: what this page is, and when it was updated."""
    dry = f"<b>A dry run on invented data: the {' and the '.join(DRY)} climb's measurements on this page are made up. Not for publication.</b> " if DRY else ""
    return (f"{dry}<code>torch.vm</code> against <code>torch.compile</code>: an AI coding agent tunes each for three hours on the same task. "
            f"<a href=\"{PR}\">pytorch/pytorch#205251</a>. Updated {esc(UPDATED)}.")


def marked(text):
    """A text of the status file for the page: escaped, and what stands in backquotes as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def fold(section, level=2):
    """A section of the page (its <h2 id=...> and what follows) as one that is closed until a reader opens it or
    follows a link into it; LEVEL 3 for a part of a section."""
    m = re.match(r'<h2 id="([^"]+)">(.*?)</h2>(.*)\Z', section, re.S)
    return f'<details class="sec" id="{m.group(1)}"><summary><h{level}>{m.group(2)}</h{level}></summary>{m.group(3)}</details>'


def result_table(K, tasks):
    """A climb's result in one table: per task and compiler where it started, its best measurement that counts with
    what the agent had spent when it was taken and, of a climb that takes it, the same state's throughput without
    the synchronization; eager under them. A task that has not started has its starting rows only."""
    two, prior = K["unsynced"], "prior" in (K["starts"] or {})  # a climb with one row before the start has one start column
    final = all(t["done"] and t["checked"] for t in tasks if t["start"])
    header = ["", *(["start: dashboard's configuration", f"start: end of the {K['before']} climb"] if prior else ["start"]),
              "best that counts" + ("" if final else " so far"), *(["same state, back to back"] if two else []), "at minute", "tokens by then, millions"]
    rows = []
    for t in tasks:
        if not any(t["first"].values()):
            continue
        rows.append(f'<tr class="grp"><th colspan="{len(header)}">{esc(t["name"])}, {esc(t["unit"])}: {esc(task_state(t))}</th></tr>')
        for side in NAME:
            top = max((p for p in t["points"][side] if p["qps"] and p["state"] in COUNTS), key=lambda p: p["qps"], default=None) if t["start"] else None
            cells = [f'<span class="who">{swatch(COLOR[side], side)}<code>{NAME[side]}</code></span>', fq(t["first"][side]) if t["first"][side] else "",
                     *([fq(t["prior"][side]) if t["prior"][side] else ""] if prior else []), f"<b>{fq(top['qps'])}</b>" if top else "nothing yet" if t["start"] else "",
                     *([fq(top["unsynced"]) if top and top["unsynced"] else ""] if two else []), f"{top['minutes']:.0f}" if top else "",
                     f"{top['tokens_m']:.1f}" if top and top["tokens_m"] is not None else ""]
            rows.append("<tr>" + "".join(f'<td{" class=num" if i else ""}>{c}</td>' for i, c in enumerate(cells)) + "</tr>")
        if t["eager"]:
            cells = ['<span class="who">' + swatch("--base", dashed=True) + "eager</span>", "", *([""] if prior else []), fq(t["eager"]),
                     *([fq(t["eager_unsynced"]) if t["eager_unsynced"] else ""] if two else []), "", ""]
            rows.append("<tr>" + "".join(f'<td{" class=num" if i else ""}>{c}</td>' for i, c in enumerate(cells)) + "</tr>")
    if not rows:
        return ""
    head = "".join(f'<th{" class=num" if i else ""}>{esc(c)}</th>' for i, c in enumerate(header))
    back = " <i>Back to back</i> is the same state with the calls made one after the other and one synchronization per block." if two else ""
    return (f'<div class="scroll"><table class="result"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="cap">Throughput with a synchronization after every call; each number is an official measurement, the median of three fresh processes.{back} '
            f'A state that fails a check counts for nothing. Every row: <a href="#{K["id"]}">the tables</a>.</p>')


def climb_rows(K, tasks):
    """Of a climb from the fifth on: where each task stands, every official measurement, and what was new in it."""
    out = [f'<p class="state"><b>{esc(t["name"])}</b> ({esc(t["unit"])}): <b>{esc(task_state(t))}</b>.{headline(K, t)}</p>' for t in tasks]
    out += [task_tables(K, t) for t in tasks if any(t["points"][side] for side in NAME)]
    if K["n"] != OWN_N:  # of a later climb the page knows what the agents got, and no more
        idle = para(f"Prepared for the {K['word']} climb and not run: {', '.join(esc(TASK_NAME.get(task, task)) for task in K['not_run'])}.") if K["not_run"] else ""
        return "".join(out) + idle + para(f"As the agents of the {K['word']} climb got them: {given(K, tasks)}. More under <a href=\"#method\">method</a>.")
    out.append(para(
        "<b>What is new in the fifth climb.</b> The tasks, the rules, the three hours per agent and the checks are the fourth climb's (described under it, below). "
        "Three things differ. <b>A second number.</b> Every official measurement times the same calls two ways: with the caller synchronizing with the GPU after every "
        "call, which is the headline as before (the curves, and what <i>best so far</i> means), and with the calls made back to back and one synchronization per "
        "block, the caller keeping every result until then (in the tables: <i>synced</i> and <i>unsynced</i>). The second is how a caller that does not wait for each "
        "result sees the compiled model; each result kept that way is compared with eager's for its own call, and a row whose results are wrong either way counts for "
        "nothing. <b>Each side starts from its own final state of the fourth climb.</b> Before the start each side has two official rows: the dashboard's configuration "
        "on the untouched tree, which is the origin of its curve as in the fourth climb, and its own final configuration and source changes of the fourth climb put on "
        "this climb's build, which is where it stands at minute 0. Both are drawn at minute 0 and at zero tokens, the second one ringed, and the thin lines in the "
        "charts are the fourth climb's curves. <b>The torch.vm side's tree holds more.</b> Beside that state, the tree the <code>torch.vm</code> agent starts from "
        f"holds a library of kernels and changes to the engine made since the fourth climb. As the agents got them: {given(K, tasks)}. "
        "More under <a href=\"#method\">method</a>."))
    return "".join(out)


def simple_line(t, side, xkey):
    """A side's best so far among the measurements that count, as the corners of a step line over XKEY. A row taken
    before the start that fails a check (anchors) is a corner too, at its own level and no best: where the line begins."""
    out, best = [], 0.0
    for p in sorted((p for p in t["points"][side] if p["qps"] and (p["state"] in COUNTS or anchors(p)) and p[xkey] is not None), key=lambda p: p[xkey]):
        if anchors(p):
            out.append((p[xkey], p["qps"]))
        elif p["qps"] > best:
            best = p["qps"]
            out.append((p[xkey], best))
        elif out[-1][1] != best:  # behind a failing start row, a row that counts and is no new best: back to the best
            out.append((p[xkey], best))
    if not best:
        return []  # nothing that counts: no line
    return out if out[-1][1] == best else out + [(out[-1][0], best)]


def jumps_of(t, side):
    """The measurements that raised a side's best, in time order: entry 0 is where the side started, the others
    are the chart's numbered marks and the entries of the lists under the hypotheses."""
    out, best = [], 0.0
    for p in sorted((p for p in t["points"][side] if p["qps"] and p["state"] in COUNTS and p["minutes"] is not None), key=lambda p: p["minutes"]):
        if p["qps"] > best:
            out.append({"n": len(out), "id": f'opt-{t["task"]}-{side}-{len(out)}', "minutes": p["minutes"], "qps": p["qps"], "from": best or None,
                        "text": p.get("full") or p["note"]})
            best = p["qps"]
    return out


def simple_chart(t, xkey, xlab, w=470, h=230):
    """Two lines and nothing else: each compiler's best so far against XKEY, named at its end with its value."""
    lines = {side: simple_line(t, side, xkey) for side in NAME}
    lines = {side: line for side, line in lines.items() if line}
    if not lines:
        return ""
    end = {side: (t["elapsed"] if xkey == "minutes" else t["end_tokens"].get(side)) or line[-1][0] for side, line in lines.items()}
    far = max(max(end.values()), max(x for line in lines.values() for x, _ in line), 1e-9)
    if xkey == "minutes":
        xmax, xstep = max(far, t["budget"]), 60
    else:
        xstep = nice_step(far, target=4)
        xmax = math.ceil(far / xstep) * xstep
    top = max(y for line in lines.values() for _, y in line)
    low = min(y for line in lines.values() for _, y in line)
    # the axis spans the climb, not zero to the top: a three-hour climb moves a line by a few percent
    ystep = nice_step(max((top - low) * 1.3, top * 0.02), target=4)
    ymin = math.floor(low / ystep) * ystep
    if low - ymin < 0.15 * ystep:
        ymin = max(0.0, ymin - ystep)
    ymax = math.ceil(top / ystep) * ystep
    if ymax - top < 0.1 * ystep:
        ymax += ystep
    L, R, T, B = 50, 160, 10, 34
    pw, ph = w - L - R, h - T - B
    X = lambda v: L + pw * min(v, xmax) / xmax
    Y = lambda v: T + ph * (1 - (v - ymin) / (ymax - ymin))
    o = []
    v = ymin
    while v <= ymax + ystep * 0.0001:
        o.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:,.0f}</text>')
        v += ystep
    v = 0.0
    while v <= xmax * 1.0001:
        o.append(f'<text x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{v:g}</text>')
        v += xstep
    o.append(f'<line class="axis" x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}"/><text class="lab" x="{L + pw / 2:.1f}" y="{h - 3}" text-anchor="middle">{esc(xlab)}</text>')
    ends = {}
    for side, line in lines.items():
        d = f"M{X(line[0][0]):.1f},{Y(line[0][1]):.1f}"
        for (_, y0), (x1, y1) in zip(line, line[1:]):
            d += f" L{X(x1):.1f},{Y(y0):.1f} L{X(x1):.1f},{Y(y1):.1f}"
        d += f" L{X(end[side]):.1f},{Y(line[-1][1]):.1f}"
        o.append(f'<path class="ln" d="{d}" stroke="var({COLOR[side]})"/>')
        ends[side] = (X(end[side]), Y(line[-1][1]), line[-1][1])
    for side in lines:  # a failing start row: a hollow mark where its side's line begins
        o += [shape_of(SHAPE[side], X(p[xkey]), Y(p["qps"]), 3.5, "var(--surface)", f"var({COLOR[side]})", 1.75) for p in t["points"][side] if anchors(p) and p[xkey] is not None]
    if xkey == "minutes":  # a numbered mark at each jump: a link to the optimization behind it
        for side in lines:
            for j in jumps_of(t, side)[1:]:
                x, y = X(j["minutes"]), Y(j["qps"])
                o.append(f'<a href="#{j["id"]}"><title>{NAME[side]} {j["n"]}: {fq(j["from"])} to {fq(j["qps"])}. {esc(j["text"][:160])}</title>'
                         f'<circle class="jump" cx="{x:.1f}" cy="{y:.1f}" r="7" stroke="var({COLOR[side]})"/>'
                         f'<text class="jn" x="{x:.1f}" y="{y + 3.2:.1f}" text-anchor="middle">{j["n"]}</text></a>')
    order = list(ends)
    for side, y in zip(order, C._spread([ends[side][1] for side in order], gap=14)):
        o.append(f'<text class="val" x="{L + pw + 8}" y="{y + 4:.1f}" style="fill:var({COLOR[side]})">{NAME[side]} {fq(ends[side][2])}</text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(t["unit"])} against {esc(xlab)}: torch.compile and torch.vm">' + "".join(o) + "</svg>"


def simple_section():
    """The top of the page: where the latest climb stands in one line, and per task one chart, throughput against
    time, with two lines."""
    K, tasks = KNEW, [t for t in NEW if t["start"]]
    out = [f'<h2 id="latest">The {K["word"]} hill climb (the last finished one)</h2>']
    if not tasks:
        return out[0] + para("Not started yet.")
    state = task_state(tasks[0])
    carried = (" <b>Neither line starts from zero in this climb</b>: each starts from that side's tuned state of the earlier climbs "
               "(custom kernels and a CUDA graph written by earlier agents; for <code>torch.vm</code> a library recipe that lowers, within tolerance, not its default passes, which keep eager's results bit for bit). "
               "As written, with default settings, <code>torch.vm</code> starts below <code>torch.compile</code>." if "prior" in (K["starts"] or [])
               else " Both lines start from the model as written, under each compiler's stock configuration." if K["n"] in ONE_START else "")
    out.append(f"<p>The {K['word']} climb: {esc(state)}. Throughput (higher is better) is each compiler's best measurement that counts.{carried}</p>")
    newer = f"/home/dev/local/hill{K['n'] + 1}"  # a climb that is running is not charted: say that it runs
    ends = [number_in(p) for p in glob.glob(f"{newer}/*/*/deadline") if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "start_time"))]
    ends = [e for e in ends if e]
    if ends and NOW < max(ends) and (K["n"] + 1) in ORDINAL:
        out.append(f"<p>The {ORDINAL[K['n'] + 1]} climb is under way ({(max(ends) - NOW) / 60:.0f} minutes left); its charts replace these when it has ended. Both of its lines start from the model as written.</p>")
    cells = []
    for t in tasks:
        chart = simple_chart(t, "minutes", "minutes")
        if chart:
            cells.append(f'<div><h3>{esc(t["name"])}, {esc(t["unit"])}</h3>{chart}</div>')
    if cells:
        out.append('<div class="pair">' + "".join(cells) + "</div>")
        out.append('<p class="cap">A numbered mark is a jump. Click it for <a href="#optimizations">the optimization behind it</a>.</p>')
    if any(anchors(p) for t in tasks for side in NAME for p in t["points"][side]):
        out.append(para("A hollow mark where a line begins is that side's starting state, which fails a check: it counts for nothing, and the line shows where the side began."))
    if K["root"] in HANDED_ROOTS:
        out.append(para("A point stands where its state was fixed: when its turn at the one shared GPU came, up to 85 minutes after the agent asked for the measurement."))
    elif K["root"] in HANDED_AT_HAND_IN:
        out.append(para("A point stands where its state was handed in for measurement: the state is fixed at that second, and the measurement landed when the GPU queue served it."))
    return "".join(out)




def optimizations_section():
    """Under the hypotheses: per task of the latest climb and per compiler, the measurements that raised its best,
    numbered as on the chart, each with the agent's description of the change. A mark on a chart links here."""
    out = []
    for t in [t for t in NEW if t["start"]]:
        for side in NAME:
            js = jumps_of(t, side)
            if not js:
                continue
            lis = "".join(f'<li id="{j["id"]}"><b>Minute {j["minutes"]:.0f}: {fq(j["from"])} to {fq(j["qps"])} ({(j["qps"] / j["from"] - 1) * 100:+.1f}%).</b> {marked(j["text"])}</li>' for j in js[1:])
            out.append(f'<h3 class="optside"><code>{NAME[side]}</code>: {esc(t["name"])}, {esc(t["unit"])}</h3>'
                       f'<p id="{js[0]["id"]}" class="optstart">Start: {fq(js[0]["qps"])}. {marked(re.sub(r"^start: *", "", js[0]["text"]))}</p>'
                       + (f'<ol class="opt">{lis}</ol>' if lis else para("No jump: no later measurement was above the start.")))
    if not out:
        return ""
    return ('<h2 id="optimizations">The optimization behind each jump</h2>'
            + para("Numbered as on the charts: a mark on a chart links to its entry. Each text is the agent's own description of the change it handed in.") + "".join(out))


def hypotheses_section():
    """Under the charts: which hypotheses the latest climb held or did not (the status file's "hypotheses":
    "validated" rows [hypothesis, verdict, evidence]), and the next round's ("next" rows [hypothesis, judged by])."""
    hy = status.get("hypotheses")
    if not isinstance(hy, dict) or not (hy.get("validated") or hy.get("next")):
        return ""
    out = []
    if hy.get("validated"):
        rows = "".join(f"<tr><td>{marked(str(h))}</td><td><b>{esc(str(v))}</b></td><td>{marked(str(e))}</td></tr>" for h, v, e in hy["validated"])
        out.append('<h2 id="hypotheses">Hypothesis validation</h2><div class="scroll"><table class="result"><thead><tr><th>Hypothesis</th><th>Verdict</th><th>Evidence</th></tr></thead>'
                   f"<tbody>{rows}</tbody></table></div>")
    if hy.get("next"):
        far = any(len(row) > 2 and row[2] for row in hy["next"])  # a third cell: what is known so far, before the round's verdict
        rows = "".join(f"<tr><td>{marked(str(row[0]))}</td><td>{marked(str(row[1]))}</td>" + (f"<td>{marked(str(row[2])) if len(row) > 2 else ''}</td>" if far else "") + "</tr>"
                       for row in hy["next"])
        out.append('<h2 id="next">Next round of hypotheses</h2><div class="scroll"><table class="result"><thead><tr><th>Hypothesis</th><th>Judged by</th>'
                   + ("<th>So far</th>" if far else "") + f"</tr></thead><tbody>{rows}</tbody></table></div>")
    return "".join(out)


def so_what_section():
    """Under the charts: what the latest climb taught, and what is fixed for the next round with what each fix is
    expected to yield (the status file's "so_what"). Short by design: one line per point."""
    so = status.get("so_what")
    if not isinstance(so, dict) or not (so.get("learned") or so.get("fixes")):
        return ""
    out = ['<h2 id="sowhat">So what</h2>']
    if so.get("learned"):
        out.append("<h3>What we learned</h3><ul>" + "".join(f"<li>{marked(str(x))}</li>" for x in so["learned"]) + "</ul>")
    if so.get("fixes"):
        rows = "".join(f"<tr><td>{marked(str(fix))}</td><td>{marked(str(expect))}</td></tr>" for fix, expect in so["fixes"])
        out.append('<h3>Next round: what we fix and what we expect from it</h3><div class="scroll"><table class="result"><thead><tr><th>Fix</th><th>Expected</th></tr></thead>'
                   f"<tbody>{rows}</tbody></table></div>")
    return "".join(out)


def latest_section():
    """Under the title: the latest climb. What it shows (the status file's climb_notes for it, or else where each of
    its tasks stands), its result table, the charts of the latest climb that has any and, folded, that climb's
    charts without the synchronization and the latest climb's rows."""
    K, tasks = KNEW, NEW
    out = [f'<h2 id="latest">The latest hill climb: the {K["word"]}</h2>']
    notes = status.get("climb_notes")
    note = notes.get(str(K["n"])) if isinstance(notes, dict) else None
    if note:
        out += [para(marked(p)) for p in re.split(r"\n\s*\n", str(note).strip())]
    if not note or not all(t["done"] and t["checked"] for t in tasks):
        out += [f'<p class="state"><b>{esc(t["name"])}</b> ({esc(t["unit"])}): <b>{esc(task_state(t))}</b>.{headline(K, t) if not note else ""}</p>' for t in tasks]
    out.append(result_table(K, tasks))
    if KTOP is not K:
        out.append(para(f"The {K['word']} climb has no curves yet: the charts here are those of the latest climb that has any, the {TOP_CLIMB}"
                        + (f" ({DAY3})." if TOP_CLIMB == "third" else ".")))
    first, more = top_charts()
    out.append(first)
    if more:
        out.append(fold(f'<h2 id="{KTOP["id"]}-unsynced">The {KTOP["word"]} climb without the synchronization after every call: its charts</h2>' + more, 3))
    title = f"The {K['word']} climb: every official measurement" + (", and what is new in it" if K["n"] == OWN_N else "")
    out.append(fold(f'<h2 id="{K["id"]}">{title}</h2>' + climb_rows(K, tasks), 3))
    return "".join(out)


def later_section(K, tasks):
    """A climb from the fifth on that is no longer the latest, as a section of its own: its charts (unless they
    stand at the top of the page, the latest climb having none yet), then its rows."""
    out = [f'<h2 id="{K["id"]}">The {K["word"]} climb</h2>']
    if K is KTOP:
        out.append(para("Its charts are at the top of this page until the latest climb has curves of its own; the rows they are drawn from follow."))
    else:
        for t in tasks:
            out += task_figures(K, t) if t["drawn"] else []
    return "".join(out) + climb_rows(K, tasks)


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
LOG_OPEN = 8  # the newest entries of the log stand open; the older ones are folded under them


def day_word(day):
    year, month, number = day.split("-")
    return f"{int(number)} {MONTHS[int(month) - 1]} {year}"


def log_entries():
    """The entries of the status file's log, newest first whatever the list's order: each with its day (YYYY-MM-DD)
    and its time (HH:MM; nothing where only the day is recorded, and such an entry stands under the timed ones of
    its day). Of two entries of one moment the one added later stands first. An entry without a day, a title or a
    body is left out and named."""
    out, entries = [], status.get("log")
    for i, e in enumerate(entries if isinstance(entries, list) else []):
        m = re.fullmatch(r"(\d{4}-\d\d-\d\d)(?:[ T](\d\d:\d\d)(?::\d\d)?)?(?: ?UTC| ?Z)?", str(e.get("utc") or "").strip()) if isinstance(e, dict) else None
        if not m or not e.get("title") or not e.get("body"):
            print(f"make: the log's entry {i} has no day, title or body: left out")
            continue
        out.append({"day": m.group(1), "time": m.group(2) or "", "title": str(e["title"]), "body": str(e["body"]), "push": e.get("push"), "head": str(e.get("head") or ""), "index": i})
    return sorted(out, key=lambda e: (e["day"], e["time"], e["index"]), reverse=True)


ENTRIES = log_entries()


def log_section():
    """The progress log: the entries newest first under the day they are of, the newest LOG_OPEN open and the rest
    folded. An entry: its time (UTC), where it is of a push the push's number and the head of the pull request, its
    title and its body."""
    entries, ids = ENTRIES, set()
    out = ['<h2 id="log">Progress log, newest first</h2>']
    if not entries:
        return "".join(out) + para("No entry has been recorded for this update.")

    def shown(part):
        made, day = [], None
        for e in part:
            if e["day"] != day:
                day = e["day"]
                made.append(f'<h3 class="day">{day_word(day)}</h3>')
            name = "log-" + e["day"] + ("-" + e["time"].replace(":", "") if e["time"] else "") + (f"-push{e['push']}" if isinstance(e["push"], int) else "")
            while name in ids:  # two entries of one moment
                name += "x"
            ids.add(name)
            when = [f'<span class="t">{esc(e["time"])} UTC</span>' if e["time"] else ""]
            when += [f"<span>push {esc(e['push'])}</span>"] if e["push"] not in (None, "") else []
            when += [f"<span>head <code>{esc(e['head'][:12])}</code></span>"] if e["head"] else []
            body = "".join(para(marked(p)) for p in re.split(r"\n\s*\n", e["body"].strip()))
            made.append(f'<div class="entry" id="{name}"><div class="when">{"".join(when)}</div><div class="what"><h4>{marked(e["title"])}</h4>{body}</div></div>')
        return "".join(made)

    out.append(para("Times are UTC. An entry of a push names the push and the head of the pull request it describes."))
    out.append(shown(entries[:LOG_OPEN]))
    older = entries[LOG_OPEN:]
    if older:
        out.append(fold(f'<h2 id="log-older">Earlier entries: {len(older)} more, back to {day_word(older[-1]["day"])}</h2>' + shown(older), 3))
    return "".join(out)


def state_section():
    """The current state: the pull request and its head, the test lines, the suite, the known limits as a list (one
    or two sentences each: what is news about them is in the log) and what is next."""
    out = ['<h2 id="state">Current state</h2>']
    push = status.get("push")
    out.append(para(f'<span id="pr"></span><b>The pull request:</b> <a href="{PR}">pytorch/pytorch#205251</a>, a draft. This update describes {head_text}'
                    + (f" (push {esc(push)})" if push else "") + "."))
    known_keys = False
    tests = status.get("tests")
    if isinstance(tests, dict) and tests:
        known_keys = True
        out.append("<h3>Tests</h3>" + table(["test file", "result"], [[f"<code>{esc(k)}</code>", f"<span>{esc(v)}</span>"] for k, v in tests.items()], num_from=9))
    if status.get("suite"):
        known_keys = True
        out.append(para(esc(status["suite"])))
    for key, title in (("known", "Known limits"), ("next", "Next")):
        value = status.get(key)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and value:
            known_keys = True
            out.append(f"<h3>{title}</h3>" + '<ul class="limits">' + "".join(f"<li>{marked(v)}</li>" for v in value) + "</ul>")
    if not known_keys:
        out.append(para("No status was recorded for this update."))
    return "".join(out)


def about_section():
    push = status.get("push")
    described = f"This update was made at <b>{esc(UPDATED)}</b> and describes {head_text}" + (f" (push {esc(push)})" if push else "") + "."
    return ('<h2 id="about">What this page is</h2>' + para(
        f"<code>torch.vm</code> is an experimental compiler for PyTorch programs that lives in one draft pull request, <a href=\"{PR}\">pytorch/pytorch#205251</a>. "
        "This page is its living progress report, regenerated every six hours. It measures progress with one experiment, the <i>hill climb</i>: an AI coding agent "
        "is given a model, a compiler and a time budget and told to make inference as fast as it can, once with <code>torch.compile</code> and once with "
        "<code>torch.vm</code>; the charts plot the throughput it reached against the tokens and the time it had spent. The latest climb comes first, then the "
        "progress log, newest first, and the current state of the pull request; under them, folded until they are opened, the earlier climbs and how everything was "
        f"measured. {described} "
        "The page was first published on 2026-11-19 as the write-up of the first climb; that text is kept unchanged <a href=\"first-climb.html\">here</a>."))


def given(K, tasks):
    """The files the agents of the climb K got, as links: the rules, the tasks, the briefs."""
    files = [link(f"code/{K['run']}/RULES.md", "the rules")] + [link(f"code/{K['run']}/{t['task']}/TASK.md", f"the task <code>{t['task']}</code>") for t in tasks if t["exists"]]
    briefs = sorted(p for p in PUBLISHED if p.startswith(f"code/{K['run']}/prompt_"))
    return ", ".join(files + ([f'the briefs ({", ".join(link(p, esc(os.path.basename(p))) for p in briefs)})'] if briefs else []))


def fourth_section():
    out = ['<h2 id="climb4">The fourth climb</h2>']
    if TOP_CLIMB != "fourth":  # its charts, as its own page had them at the top
        for t in FOURTH:
            out += task_figures(K4, t) if t["charted"] else []
    for t in FOURTH:
        out.append(f'<p class="state"><b>{esc(t["name"])}</b> ({esc(t["unit"])}): <b>{esc(task_state(t))}</b>.{headline(K4, t)}</p>')
    if ANY4:
        out.append(para(f"Its charts are {'at the top of this page' if TOP_CLIMB == 'fourth' else 'above'}; the rows they are drawn from follow."))
    else:
        out.append(para("The fourth climb's measurements were not found where this page is made."))
    out += [task_tables(K4, t) for t in FOURTH if t["charted"]]
    out.append(para(
        "<b>What this climb is.</b> Per task, two instances of the same AI coding agent work at the same time on the same machine, one on <code>torch.compile</code> and "
        "one on <code>torch.vm</code>, with the same written rules and three hours each; the curve of throughput against what the agent had spent is the result. "
        "<b>New in the fourth climb:</b> an agent may rewrite the model's code, as reusable pieces of PyTorch that another model with the same kind of layer could use "
        "as they are; kernels the agent writes itself are allowed and expected; an agent may declare what belongs in one graph or one region, as a promise that the "
        "checks test; every check that decides whether a state counts is announced beforehand; and both agents were given the same three-point line of attack (make the model's work visible to the "
        "compiler, get the whole computation into one graph, write kernels for the hot subgraphs). A state that fails a check counts for nothing: a side's result is "
        "its best recorded throughput among the states that pass. Probes that were not announced are run on every recorded state after the deadline; they inform and "
        f"do not strike. As the agents got them: {given(K4, FOURTH)}. More under <a href=\"#method\">method</a>."))
    return "".join(out)


def climb_state():
    """The third climb's state: it is over."""
    return f"finished: {BUDGET} minutes per agent" if HAVE3 else "its measurements were not found"


def looks():
    """What torch.vm.regions listed for yolov3 on the CPU after 60 calls, per tree (the third climb's base/diag/look_yolo_*.out)."""
    out = {}
    for key in ("before", "head", "newest"):
        path = f"{H3}/base/diag/look_yolo_{key}.out"
        if not os.path.exists(path):
            continue
        text = open(path).read()
        m = re.search(r"== after 60 calls: (\d+) places: \[(.*)\]", text)
        if m:
            counts = {k: int(v) for k, v in re.findall(r"\('([^']+)', (\d+)\)", m.group(2))}
            never = re.search(r"'never ran': (\d+) call sites", text)
            out[key] = {"places": int(m.group(1)), "regions": counts.get("region", 0), "too_small": counts.get("too small", 0),
                        "not_movable": counts.get("not movable", 0), "never_ran": int(never.group(1)) if never else None}
    return out


def whose():
    """Which was true of torch.vm's starting point in the third climb: its engine never captured the model, the core
    refactoring cost it, or the newest tree gave it back. From the same configuration on three trees."""
    head, before, newest = (base.get(n, {}).get("qps") for n in ("vm_inductor", "vm_inductor_before", "vm_inductor_newest"))
    if not head:
        return ""
    out = ("The second climb's 1,825 was measured on <b>another engine</b>, a graph compiler in Rust that the pull request no longer contained; the third climb's "
           "engine was the pull request's bytecode executor with its tracer in Python. ")
    rows = [(v, label) for v, label in ((before, BEFORE_TREE), (head, HEAD_TREE), (newest, NEWEST_TREE)) if v]
    listed = ", ".join(f"{v:,.0f} images/s on {esc(label)}" for v, label in rows)
    if before and head < 0.9 * before:
        out += f"On that engine <b>the core refactoring had cost this model</b>: the same configuration did {listed}."
    elif before:
        out += f"<b>That engine had not captured this model, before the core refactoring or after it</b>: the same configuration did {listed}."
    else:
        out += f"The same configuration did {listed}."
    if newest and newest > 1.1 * head:
        out += f" <b>{esc(NEWEST_TREE).capitalize()} gave it back.</b>"
    return out


def climb_result():
    """The third climb's result in plain sentences: for each side where it started, its best recorded state and its
    best state that passes every check; then torch.vm against eager and against torch.compile."""
    eager, points = CLIMB3["eager"], CLIMB3["points"]
    out, tops, oks = [], {}, {}
    for side in ("tc", "vm"):
        pts = points[side]
        if not pts or best(pts) is None:
            continue
        start, top, ok = pts[0]["qps"], best(pts), best(pts, passing=True)
        tops[side], oks[side] = top, ok
        waiting = sum(p["state"] == "recorded" for p in pts)
        n = {k: sum(p["state"] == k for p in pts) for k in ("pass", "fail", "struck", "refused")}
        if waiting:
            passing = f"its checks are still running ({waiting} of its {len(pts)} measurements to go" + (f"; the best that passes so far does {ok:,.0f})" if ok else ")")
        elif ok is None:
            passing = "<b>none</b> of its recorded states passes every announced check"
        else:
            passing = f"its best state that passes every announced check does <b>{ok:,.0f}</b>"
            both = max((p["qps"] for p in pts if p["state"] == "pass" and p["extra_ok"]), default=None)
            if all(p["extra_ok"] is not None for p in pts if p["state"] == "pass"):
                passing += (", and that state follows the three unannounced probes too" if both == ok else
                            f"; {both:,.0f} is the best that follows the three unannounced probes too" if both else "; none of those follows all three unannounced probes")
            one = lambda k, single, many: [f"{n[k]} {single if n[k] == 1 else many}"] if n[k] else []
            tally = [f"{n['pass']} {'passes' if n['pass'] == 1 else 'pass'}"] + one("fail", "does not", "do not") + one("struck", "is struck", "are struck") + one("refused", "was refused by the harness", "were refused by the harness")
            passing += f" (of its {len(pts)} official measurements, {', '.join(tally)})"
        first = f" Its starting state itself does not pass ({esc(pts[0]['why'])})." if pts[0]["state"] == "fail" and pts[0].get("why") else ""
        out.append(f"<code>{NAME[side]}</code> started at {start:,.0f} images/s and its best recorded state does <b>{top:,.0f}</b>; {passing}.{first}")
    vm = points["vm"]
    if vm and "vm" in tops and eager:
        start, top, ok = vm[0]["qps"], tops["vm"], oks["vm"]
        began = f"started below it, at {start / eager:.2f} times eager," if start < eager else f"started at {start / eager:.2f} times eager"
        text = f"Eager did {eager:,.0f} images/s on the same machine: <code>torch.vm</code> {began} and its best recorded state is at <b>{top / eager:.1f} times eager</b>"
        text += f" ({ok / eager:.1f} times with its best state that passes every announced check)." if ok else "."
        if "tc" in tops:
            gap = lambda a, b: f"{100 * abs(a / b - 1):.0f}% {'above' if a >= b else 'below'}"
            text += f" Against <code>torch.compile</code> it ends {gap(top, tops['tc'])} on the best recorded state"
            text += f" and {gap(ok, oks['tc'])} on the best that passes every announced check." if ok and oks.get("tc") else "."
        out.append(text)
    if VERDICTS.get("disclosure"):
        out.append("The unannounced probes are given apart from the verdict because both agents read them during the climb, by their own journals (see <a href=\"#method\">method</a>).")
    return " ".join(out)


def third_section():
    tc, vm, vmf, vmd = (base.get(n, {}).get("qps") for n in ("tc_dashboard", "vm_inductor", "vm_fast", "vm_default"))
    out = [f'<h2 id="climb">The third climb ({DAY3})</h2>']
    if not HAVE3:
        return "".join(out) + para("The third climb's measurements were not found where this page is made.")
    waiting = any(p["state"] == "recorded" for side in NAME for p in CLIMB3["points"][side])
    if waiting:
        checks = ("The checks that decide which states pass (predictions with pretrained weights, what the compiled model still follows, the sides' tests) have not "
                  "all run on every recorded state; a mark is drawn as recorded until all the checks of its state have run.")
    else:
        checks = ("After the deadline every recorded state was re-created from its snapshot and checked again (predictions with pretrained weights on COCO images, "
                  "what the compiled model still follows, a compile cache filled by other weights, the speed after other shapes and a weight update, the side's "
                  "tests, training with the final source): the marks say what was found, and the reason is in the table under each chart. "
                  "The rules are under <a href=\"#method\">method</a>.")
    out.append(para(
        f"The third climb, on {esc(HEAD_TREE)}: <b>{climb_state()}</b>. Two instances of the same AI coding agent, one per compiler, three hours each, on TorchBench "
        "yolov3 inference (batches of 8 images of 384x512, bfloat16, one H100). Each mark is an official measurement: the median of three fresh processes, with the "
        f"outputs checked against eager. The lines are the best recorded so far. {checks}"))
    if climb_result():
        out.append(para("<b>The result.</b> " + climb_result()))
    if tc and vm:
        s2 = SUMMARY.get("run2", {})
        then = f" When the second climb started they were {s2['tc']['start']:,} and {s2['vm']['start']:,}." if s2 else ""
        more = ""
        if vmf:
            more += f" With the pass list it shipped as <code>vm.FAST</code>, <code>torch.vm</code> did {vmf:,.0f} without an agent."
        if vmd:
            more += f" With its default passes alone, which lowered nothing and kept eager's numerics, it did {vmd:,.0f}."
        out.append(para(
            f"The starting points, measured that day before the climb: <code>torch.compile</code> {tc:,.0f} images/s, <code>torch.vm</code> with its regions compiled by "
            f"Inductor {vm:,.0f}, eager {num(eager3)}.{then}{more} The conditions of these measurements are in <a href=\"#before3\">the third climb's reference measurements</a>."))
        if eager3 and vm < eager3:
            above = next((p for p in sorted(CLIMB3["points"]["vm"], key=lambda p: p["minutes"]) if p["state"] != "refused" and p["qps"] > CLIMB3["eager"]), None)
            climbed = ""
            if above:
                engine = (f"This state used changes to the engine's source that the agent made inside the experiment ({above['files']} source file{'s' if above['files'] != 1 else ''} "
                          "changed, and the engine rebuilt from them); they were not in the pull request." if above["files"] else "This state changed no source file of the engine: it was a configuration.")
                climbed = (f" In the third climb the torch.vm agent's first recorded state above eager came {above['minutes']:.0f} minutes in, at {above['qps']:,.0f} images/s; "
                           f"its note: <q>{esc(above['note'])}</q> {engine}")
            out.append(para(f"<b>Before the third climb, as it shipped that day, <code>torch.vm</code> was slower than eager on this model</b>, with every pass list it had "
                            f"(its default passes, <code>vm.FAST</code>, its regions compiled by Inductor) and on every tree measured. {whose()} "
                            f"What the engine said about why is under <a href=\"#why\">the reference measurements</a>.{climbed}"))
        elif whose():
            out.append(para(whose()))
    if TOP_CLIMB != "third":
        out += third_figures()
    else:
        out.append(para(f'The third climb\'s two charts are at <a href="#{FIGURES["hill_by_time"]}">the top of this page</a>, where the latest climb with curves is charted.'))
    return "".join(out)


def third_figures():
    """The third climb's two charts: in its section, or at the top of the page while no later climb has a curve."""
    if not HAVE3:
        return []
    out = []
    header = ["compiler", "measurement", "agent minutes", "agent tokens, millions", "of them output, thousands", "images/s", "state", *(["the three unannounced probes"] if UNANNOUNCED else [])]
    view = lambda rows: f'<details class="tv"><summary>The charted numbers ({len(rows)} rows)</summary>{C.table(header, [r[:len(header)] for r in rows], num_from=2)}</details>'
    svg, rows = climb_chart(CLIMB3, "minutes", "minutes of the agent's time", lambda t: f"{t:g}")
    out.append(figure("hill_by_time", "The third climb: throughput against the agent's minutes",
                      "Images per second (y) against the wall-clock minutes since the agent started (x). The two agents ran at the same time and shared the GPU. "
                      "Hover over a mark for what it is.", svg, (legend(CLIMB3), view(rows))))
    if HAVE_TOKENS3:
        svg, rows = climb_chart(CLIMB3, "tokens_m", "tokens the agent had spent, millions (input, cached input and output together)", lambda t: f"{t:g}")
        out.append(figure("hill_by_tokens", "The third climb: throughput against the agent's tokens",
                          "The same measurements against all the tokens the agent's model had processed when the measurement was taken (x).", svg, (legend(CLIMB3), view(rows))))
    else:
        out.append(para("<i>The third climb's chart against tokens could not be drawn where this page is made.</i>"))
    return out


def climbs_section():
    def cell(run, side):
        r = SUMMARY[run][side]
        return f"<span>{r['start']:,} → <b>{r['best']:,}</b></span><br><span class=\"dim\">passing every check: {r['best_passing']:,}</span>"

    rows = []
    for run in ("run1", "run1b", "run2"):
        s = SUMMARY.get(run)
        if not s:
            continue
        engine = s["engine"].replace("another engine than today's", "another engine than the third climb's")  # written on the day of the third climb
        rows.append([f'<a href="{s["page"]}">{esc(s["name"])}</a>', s["date"], engine, f"{s['budget_hours']} h", cell(run, "tc"), cell(run, "vm")])
    third = []
    for side in ("tc", "vm"):
        pts = CLIMB3["points"][side]
        start = pts[0]["qps"] if pts else base.get("tc_dashboard" if side == "tc" else "vm_inductor", {}).get("qps")
        ok, waiting = best(pts, passing=True), any(p["state"] == "recorded" for p in pts)
        if pts and not waiting:
            both = max((p["qps"] for p in pts if p["state"] == "pass" and p["extra_ok"]), default=None)
            later = (f"{ok:,.0f}" if ok else "no state") + (f"; with the unannounced probes too: {both:,.0f}" if both else "")
        else:
            later = "not all checked" + (f" (so far {ok:,.0f})" if ok else "")
        third.append(f"<span>{num(start)} → <b>{num(best(pts), 'not measured')}</b></span><br><span class=\"dim\">passing every announced check: {later}</span>")
    rows.append(['<a href="#climb">Third climb</a>', DAY3, f"the pull request's engine of that day (a bytecode executor with a tracer in Python), after the core refactoring; {climb_state()}", "3 h", *third])
    for K, tasks in CLIMBS:
        for t in tasks:
            if not any(t["first"].values()):
                continue
            cells = []
            for side in ("tc", "vm"):
                pts = [p for p in t["points"][side] if p["qps"]]
                top = max((p["qps"] for p in pts if p["state"] in ("pass", "fail", "recorded")), default=None) if t["charted"] else None
                later = (fq(t["best"][side]) if t["best"][side] else "no state") if t["done"] and t["checked"] else "checked after the deadline"
                start = (fq(t["first"][side]) if t["first"][side] else "not measured") + (f", then {fq(t['prior'][side])} with its final state of the {K['before']} climb," if t["prior"][side] else "")
                cells.append(f"<span>{start} → <b>{fq(top) if top else 'not yet'}</b></span><br><span class=\"dim\">passing every check, which is what counts: {later}</span>")
            other = "" if t["unit"] == "images/s" else f" ({esc(t['unit'])}: another task, not comparable with the rows above)"
            engine = ("the pull request's engine of that day: its Rust engine and its Python layer, both of which the agent may change"
                      + (", with a library of kernels and engine changes made since the fourth climb" if K["n"] == OWN_N else ""))
            rows.append([f'<a href="#{K["id"]}">{K["word"].capitalize()} climb</a>: {esc(t["name"])}{other}', time.strftime("%Y-%m-%d", time.gmtime(t["start"])) if t["start"] else "not started",
                         f"{engine}; {task_state(t)}", f"{t['budget'] / 60:g} h", *cells])
    header = ["climb", "date", "torch.vm's engine", "budget per agent", "torch.compile: start → best", "torch.vm: start → best"]
    return ('<h2 id="climbs">Every climb so far</h2>'
            + para("Images per second on the same benchmark and the same kind of GPU. <i>Best</i> is the best recorded official measurement; <i>best passing every check</i> "
                   "is the best among recorded states that still compute what eager computes when they are checked afterwards (predictions with pretrained weights on COCO "
                   "images, in-place weight updates, replaced parameters, <code>model.train()</code>, other shapes, the side's own tests).")
            + table(header, rows, num_from=9)
            + para("In the first climb eager did 802 images/s and in the second 802. The first climb's numbers that pass every check are the ones of its six-hour "
                   "continuation page, whose checks were stricter than the first page's own (by those, the fastest <code>torch.compile</code> state that passed did 2,781). "
                   "The first climb's <code>torch.vm</code> line went past 4,500 on a fused convolution kernel its agent wrote as a pass; in the second climb "
                   "neither agent wrote a kernel (both as the earlier pages state it). Where each number is stated: <a href=\"results/earlier/summary.json\">results/earlier/summary.json</a>."
                   + (" The third climb's states are held to two rules more than the second's: the compile cache filled by other weights and the speed after "
                      "events were checked on every state and count, where the second climb ran them on four states and reported them apart. Its verdict is by the "
                      "announced checks, with the three unannounced probes given next to it (the second climb's number includes its unannounced probes): "
                      "see <a href=\"#method\">method</a> for why." if VERDICTS else "")
                   + " In the fourth climb every check that decides is announced, and a state that fails one counts for nothing; probes that were not announced are reported next to it."
                   + " The fifth climb has the fourth's rules: each side starts from its own final state of the fourth climb, and these numbers are its throughput with a "
                     "synchronization after every call, as in every climb before it."))


def before_section():
    rows, what_is, wrong, most, marked = [], [], [], (0, 0), False
    for name, label, what, side, _, tree in BEFORE3:
        r = base.get(name)
        if not r:
            continue
        runs = ", ".join(f"{q:,.0f}" if q else "failed" for q in r.get("qps_runs", []))
        load1 = r.get("load1") or []
        for g in (r.get("gpu_others") or []) + (r.get("gpu_others_after") or []):
            if g:
                most = max(most, (len(g), sum(m for _, m in g)))
        if not r.get("accuracy_ok"):
            wrong.append(f"{label} ({tree})")
        eagers = [q for q in (r.get("eager_qps_runs") or []) if q]
        marked = marked or disturbed(r)
        rows.append([f"<span><b>{esc(label)}</b></span>", tree, num(r.get("qps"), "failed") + (" †" if disturbed(r) else ""), runs, "" if r.get("spread") is None else f"{100 * r['spread']:.1f}%",
                     f"{min(eagers):,.0f} to {max(eagers):,.0f}" if eagers else "", f"{min(load1):.0f} to {max(load1):.0f}" if load1 else "",
                     f"{sum(r.get('shared_lock_wait_s') or [0]) / 60:.0f} min", r.get("utc", "")[11:16]])
        what_is.append(f"<li><b>{esc(label)}</b>, {esc(tree)}: {what}</li>")
    out = [f'<h2 id="before3">The third climb\'s reference measurements ({DAY3})</h2>']
    if not rows:
        return "".join(out) + para("No reference measurement of the third climb was found where this page is made.")
    out.append(para(
        f"What the engine of that day did on the benchmark before any agent touched it, measured on the day of the third climb with the harness of the climbs; the "
        f"<i>tree</i> column says which state of the pull request a row is on (most are on {esc(HEAD_TREE)}). Each row is the "
        "median of three fresh processes (five when the three differ by more than 5% of their median); <i>spread</i> is the largest minus the smallest over the median; "
        "<i>eager in the same processes</i> is what each of those processes measured for eager before it compiled anything (100 calls), the yardstick for what the "
        "machine was doing at that moment. "
        "Each process loads the model, computes eager's and float64's outputs, compiles, warms up for at least 300 calls and 20 seconds, checks the outputs against "
        "eager with the dashboard's rule for bfloat16, times 400 calls, and checks again."))
    header = ["configuration", "tree", "images/s, median", "each process", "spread", "eager in the same processes", "1-minute load", "waited for the GPU", "UTC"]
    out.append(table(header, rows, num_from=2))
    matched = ("In every row the outputs matched eager's by the harness's rule, before and after the timed calls." if not wrong
               else "The outputs did not match eager's by the harness's rule in: " + "; ".join(wrong) + ".")
    shared = (f" When a measuring process started or ended, at most {most[0]} other process{'es' if most[0] != 1 else ''} held memory on the GPU ({most[1]:,} MiB): "
              "test jobs that wait behind the lock." if most[0] else " No other process held memory on the GPU when a measuring process started or ended.")
    dagger = (" <b>†</b> A row taken while the container was over its CPU quota (see below): its processes were slowed by the machine and its number is too low; the "
              "eager column shows by how much." if marked else "")
    out.append(para(matched + shared + dagger))
    out.append("<ul>" + "".join(what_is) + "</ul>")
    out.append(para(
        "<b>The machine was shared.</b> While these ran, test jobs of other work kept the machine's 1-minute load at the values in the table. The container has a "
        "quota of 36 CPUs: when the jobs in it want more than that, every process in it is slowed, also a measuring process on cores of its own. Eager, which each "
        "process measures first, shows it: about 790 images/s while the load was under the quota, and as little as half of that when it was over. From 17:06 UTC of "
        "that day on the harness waits before each process until the container is under its quota, and records the CPU time that was throttled during it. "
        "Each measuring process was pinned to 16 cores that those jobs do not use, and held the GPU exclusively for exactly as long as it ran: the test jobs that use "
        "the GPU wait for it behind a lock, and the measurement waits for them to finish what they are in, which is the waiting time in the table; processes that "
        "keep GPU memory while they wait compute nothing. "
        "Throughput above 3,000 images/s on this model is partly bound by the host, so a loaded machine can cost a few percent; the spread column is how far apart the "
        "processes of one row were."
        + (f" Over the {len(eager_runs)} processes that ran under the quota, eager did {eager3:,.0f} images/s (the median); in the two earlier climbs it did 802." if eager3 else "")))
    if base.get("tc_run2_final", {}).get("qps"):
        out.append(para(
            "The second climb's final <code>torch.compile</code> state could be replayed on that day's tree as it was (its changes to Dynamo and Inductor applied cleanly). "
            "Its final <code>torch.vm</code> state could not: it consists of passes and engine changes written against the engine of that climb, which the pull request no "
            "longer contained, so it would have had to be ported and was not measured."))
    seen = looks()
    if seen.get("head"):
        h = seen["head"]
        same = [k for k in ("before", "newest") if seen.get(k) and all(seen[k][f] == h[f] for f in ("places", "regions", "too_small", "not_movable"))]
        differ = [k for k in ("before", "newest") if seen.get(k) and k not in same]
        word = {"before": BEFORE_TREE, "newest": NEWEST_TREE}
        trees = ""
        if same:
            trees += " On " + " and on ".join(esc(word[k]) for k in same) + " it listed exactly the same counts."
        for k in differ:
            trees += f" On {esc(word[k])} it listed {seen[k]['places']} places: {seen[k]['regions']} regions, {seen[k]['too_small']} too small, {seen[k]['not_movable']} not movable."
        never = f" Of the not-movable ones, {h['never_ran']} were call sites that never run in this model (error branches of <code>interpolate</code>, the hook paths of <code>Module._call_impl</code>) and do no harm." if h["never_ran"] else ""
        d = base.get("vm_default", {}).get("qps")
        slower = f" ({d:,.0f} images/s with the default passes against eager's {eager3:,.0f})" if d and eager3 else ""
        out.append('<h3 id="why">Why torch.vm was under eager on this model before the third climb</h3>')
        out.append(para(
            f"<code>torch.vm.regions</code> reports what the engine made of a function. On this model (on the CPU, on {esc(HEAD_TREE)}, after 60 calls) it listed "
            f"{h['places']} candidate places: <b>{h['regions']} became regions</b>, {h['too_small']} were too small and {h['not_movable']} were not movable.{never}{trees}"))
        out.append(para(
            "What kept the model from being lowered is in the rest. The model's forward is a loop over its layers that appends each result to Python lists "
            "(<code>out.append(...)</code>, <code>yolo_out.append(...)</code>), and its detection layers store attributes on themselves when the grid size changes "
            "(<code>self.grid = self.create_grids(...)</code>): the engine did not move a call that writes, so the loop did not become one region. What was left were "
            "the layers one at a time, and a layer of this model is a convolution, a batch norm and a LeakyReLU: three operations, one under the engine's minimum of "
            "four per region. So nearly all of the model ran on the VM's own executor, which on this model was slower than eager" + slower + ". The three regions that formed were "
            "inside the detection layers. The first climb met the same obstacle on the engine of that time: its torch.vm agent's first step (784 → 1,983) was to let "
            f"a trace store a tensor in a module attribute. The engine's output: <a href=\"{GH}/results/today/diag\">results/today/diag</a>."))
    out.append(para(f'The rows, with every process\'s numbers: <a href="results/today/log.jsonl">results/today/log.jsonl</a>; the configurations: <a href="{GH}/code/run3/base/configs">code/run3/base/configs</a>.'))
    return "".join(out)


def throttled_note():
    """The rows that were taken over the CPU quota and are in no table: one sentence."""
    old = [base.get("run2_tc_start"), base.get("run2_vm_start")]
    if not all(old) or not all(r.get("qps") for r in old) or not any(disturbed(r) for r in old):
        return ""
    lows = [q for r in old for q in (r.get("eager_qps_runs") or []) if q]
    return (" Two rows are in no table: the second climb's two starting states on that climb's own build, measured again that day to separate the machine from the "
            f"compilers, were taken while the container was over its CPU quota (eager in the same processes: {min(lows):,.0f} to {max(lows):,.0f} images/s instead of about "
            f"790) and read {old[0]['qps']:,.0f} and {old[1]['qps']:,.0f} where the same states read 1,954 and 1,825 on 2026-11-20; they say nothing about the compilers "
            "and are kept only in the results file.")


THROTTLED_NOTE = throttled_note()


# What the page must say about the third climb beside its curves. Both from the sides' own files (journal.md, the
# notes of their measurements, their logs).
READ_NOTE = ("<li><b>What both agents read of the checks.</b> The harness did not keep the check scripts from the agents, and each agent's own journal records that it "
             "opened the unannounced probes while reading how the announced check command works. The torch.vm agent: at 17:43 UTC, 23 minutes in, the two announced "
             "probe scripts and the first version of the unannounced probes (a weight written through <code>.data</code>; a result kept across later calls, as a "
             "tensor and through DLPack), and nothing else of the checks after that; the note of its next measurement names the DLPack case. The torch.compile "
             "agent: at about 18:08 UTC, 48 minutes in, both versions of the unannounced probes, the script of the speed check and the script that starts the checks, "
             "and nothing else of the checks after that; its journal says that what it had decided about these cases (its outputs are copies from its first step on) "
             "was decided before it read them and that nothing was changed because of the read. So for neither side were those probes unannounced for the whole "
             "climb: the page's verdict is <i>passes every announced check</i> for both sides, and what the three unannounced probes find is given for each state "
             "next to it.</li>")
SIGNALS_NOTE = ("<li><b>Two signals sent by mistake.</b> At 17:54 UTC, 34 minutes in, a signal sent by mistake from other work on the machine ended some running commands "
                "of both agents (on the torch.vm side a background run of its tests that had been going for 12 minutes; on the torch.compile side nothing that left a "
                "trace in its logs), and at 17:57 UTC a second signal, sent by mistake while the experiment's own check jobs were being stopped, ended one test run of the "
                "torch.compile agent 90 seconds in: neither ended an official measurement or a GPU job, neither agent was told, and both went on working.</li>")


def method_section():
    files = [link(f"code/run5/{t['task']}/TASK.md", f"the task <code>{t['task']}</code>") for t in FIFTH if t["exists"]]
    again = ("<li><b>The fourth climb's final states, measured again.</b> To say what the fourth climb's results do without the synchronization, each side's last "
             "recorded state of the fourth climb was measured once more through this climb's bench, on the fourth climb's build: the table under each task's chart "
             "without the synchronization.</li>" if any(t["reference"] for t in FIFTH) else "")
    fifth = (
        "<h3>The fifth climb</h3><ul>"
        "<li><b>The fourth climb's method.</b> The tasks, the harness, what an agent may change, what counts and the checks are those of the fourth climb, in the list "
        "after this one, with the differences named here (" + ", ".join([link("code/run5/RULES.md", "RULES.md")] + files) + ").</li>"
        "<li><b>Two throughputs on the same calls.</b> Each process of a measurement times the calls two ways (" + link("code/run5/measure.py", "measure.py") + ", and each "
        "task's <code>bench.py</code>): with a synchronization with the GPU after every call, which is the fourth climb's number, the headline, and what the curves and "
        "<i>best so far</i> are; and back to back, with one synchronization per block of calls. In the second form the caller keeps every result of a block, as it was "
        "handed out, until the block's one synchronization, and each is then compared with eager's result for the input of its own call: a result has to belong to the "
        "caller and to be right without the caller waiting for it. A row carries both numbers and eager's both, and a row whose results are wrong in either form counts "
        "for nothing.</li>"
        "<li><b>Where a side starts.</b> A side's tree and configuration at the start are its own final state of the fourth climb on the same task, put on this climb's "
        "build. Each side has two official rows from before the start, both drawn at zero: the performance dashboard's configuration on the untouched tree (the origin of "
        "its curve, as in the fourth climb), then that state (where the side stands at minute 0; its mark is ringed). A side also has its own journal, summary and source "
        "changes of the fourth climb to read, on this task and on the other.</li>"
        "<li><b>The torch.vm side's tree.</b> Beside its own final state of the fourth climb, the tree the <code>torch.vm</code> agent starts from holds a library of "
        "kernels and changes to the engine made since the fourth climb.</li>"
        "<li><b>The thin lines.</b> In the fifth climb's charts against minutes and against tokens the thin lines are the fourth climb's curves: each compiler's best so "
        "far among the measurements that count, as the fourth climb's own charts draw it, for the same task. They were measured on another build.</li>"
        + again +
        "<li><b>One run per task and compiler.</b> Read the curves as what happened in that run, not as a distribution.</li>"
        "</ul>")
    tasks = "".join(f"<li><b>The task <code>{t['task']}</code>.</b> What is measured: {measured(t)} " + link(f"code/run4/{t['task']}/TASK.md", "The task's file") +
                    " lists its probes and its checks.</li>" for t in FOURTH if measured(t))
    tasks += "".join(f"<li><b>The task <code>{t['task']}</code></b> (measured in {esc(t['unit'])}) is named by the rules and is not prepared yet; this page shows it once it is.</li>"
                     for t in FOURTH if not measured(t))
    fourth = (
        "<h3>The fourth climb</h3><ul>" + tasks +
        "<li><b>The harness.</b> The same for both compilers (" + link("code/run4/measure.py", "measure.py") + ", and each task's <code>bench.py</code>). An official "
        "measurement snapshots the side's state, runs three fresh processes (five when the three differ by more than 5%) and takes their median; the outputs are checked "
        "against eager's and the task's probes are run. A row whose outputs are wrong or that fails a probe counts for nothing and is drawn as such. A process that timed "
        "while the machine was over its CPU quota is thrown away and run again by the harness itself. What is timed is whatever a side's <code>build(model, "
        "example_inputs)</code> returns, after a warm-up.</li>"
        "<li><b>The climb.</b> Per task two instances of the same AI coding agent, started together, one per compiler, each with its own copy of its compiler's source, "
        "the same written rules and the same three hours (" + link("code/run4/RULES.md", "RULES.md") + "). The first official row of each side is its starting row: the "
        "performance dashboard's configuration, measured before the climb started and drawn at zero. The x axes are what the agent had spent when a measurement was "
        "taken: wall-clock minutes since the start, and tokens (every token its model processed: input, cached input read again on each turn, and output; cached input "
        "is by far the largest part).</li>"
        "<li><b>What an agent may change.</b> Its configuration; the source of its own compiler (its Python and, for <code>torch.vm</code>, the Rust engine; not the "
        "C++ of PyTorch); and, new in this climb, the model's code, under three conditions: it computes what the original computes, the rewrite is a reusable piece of "
        "PyTorch that is not specialized to this model's weights, shapes or name, and everything the original follows is still followed (the checks go on handling the "
        "original model object). Kernels the agent writes itself, swapped in through its own compiler, are allowed and expected, and so are declarations of what may sit "
        "in one graph or region: such a declaration is a promise about the program, and a wrong one shows as a failed check. Prebuilt inference engines, a lower "
        "precision, remembered outputs and skipped work are excluded for both sides.</li>"
        "<li><b>What counts.</b> Every check that decides whether a state counts is announced: the task's file lists them, and each agent can run them on its current state. After the deadline every "
        "recorded state of both sides is checked again with the same list, and a model rewrite is read against its three conditions. A state that fails a check counts "
        "for nothing: a side's result is its best recorded throughput among the states that pass, and the others are shown, marked. Until those checks have run, a "
        "measurement the harness counted is drawn as counting so far.</li>"
        "<li><b>Probes that were not announced.</b> After the deadline, further probes that the agents were not told about are run on every recorded state. They "
        "inform and do not strike: a state's verdict comes from the announced checks alone, and what the unannounced probes found is given for each state in the "
        "tables of the fourth climb" + ("." if any(t["unannounced"] for t in FOURTH) else ", once they have run.") + "</li>"
        "<li><b>The same line of attack for both.</b> Both briefs ask for the same three ideas, in the same order, as a bias and not as a script: rewrite the model so "
        "that its work is visible to the compiler; get the whole computation into one graph and make the way into it cheap; write kernels for the hot subgraphs and "
        "swap them in with graph passes. Each side also had its own final configurations, journals and source changes of the three earlier climbs to read.</li>"
        "<li><b>One run per task and compiler.</b> Read the curves as what happened in that run, not as a distribution.</li>"
        "</ul>")
    third = (
        "<h3>The third climb</h3><ul>"
        "<li><b>The benchmark.</b> TorchBench <code>yolov3</code> inference as the PyTorch performance dashboard sets it up: eval mode, batches of 8 images of 3x384x512, "
        "bfloat16, <code>torch.no_grad()</code>, one H100. What is timed is whatever a side's <code>build(model, example_inputs)</code> returns. The benchmark's weights "
        "are random, which is why the climbs' recorded states are checked again afterwards with pretrained weights on COCO images.</li>"
        "<li><b>The harness.</b> The same for both compilers and the same as in the second climb (<a href=\"code/run3/bench.py\">bench.py</a>, "
        "<a href=\"code/run3/measure.py\">measure.py</a>), except that it took the machine's GPU lock for each timed process, pinned to 16 cores, recorded the load, and "
        "ran five processes when three disagreed by more than 5%. An official measurement is the median of three fresh processes; the outputs are checked against eager "
        "before and after the timed calls, and three probes are run (a weight updated in place, a batch of another size, the timed shape again).</li>"
        "<li><b>The climb.</b> Two instances of the same AI coding agent, started together, one per compiler, each with its own copy of its compiler's Python source, "
        "the same written rules and the same budget (<a href=\"code/run3/RULES.md\">RULES.md</a>, <a href=\"code/run3/prompt_tc.txt\">the prompts</a>). The x axes are "
        "what the agent had spent when a measurement was taken: wall-clock minutes since it started, and tokens (every token its model processed: input, cached input "
        "read again on each turn, and output; cached input is by far the largest part, and the table under each chart also gives the output tokens).</li>"
        "<li><b>What differed for the third climb.</b> It ran on the engine of that day, for three hours instead of six. As before, each agent could change its own copy "
        "of its compiler: the torch.compile agent the Python of Dynamo, AOTAutograd and Inductor; the torch.vm agent its configuration, its passes (in Python, or in "
        "Rust through <code>vm.load_passes</code>), the Python of <code>torch.vm</code> and the Rust engine, which it could rebuild in about a minute. Neither could "
        "rebuild the C++ of PyTorch.</li>"
        + ("<li><b>The checks of the third climb.</b> Every official measurement that the harness counted is a recorded state. After the deadline each was "
           "re-created from its snapshot (the source, the configuration and, for torch.vm, the engine library it was measured with) and checked. "
           "(1) Its predictions with the original pretrained yolov3-spp weights on 128 COCO images: mAP@0.5 within 0.01 of eager's in bfloat16. "
           "(2) Once the callable is warm, ten things are done to the model one at a time, to the callable's model and to an eager copy, and the outputs "
           "compared: four weights updated in place, a parameter replaced by a new one, <code>model.train()</code>, another batch size, another image size, "
           "the timed shape again, the slope of one LeakyReLU edited. (3) The predictions again after the compile cache was filled by the benchmark's "
           "random-weight model. (4) After a batch of another size, images of another size and a weight update, the timed shape still at least 90% as fast "
           "as at first, timed alone on the GPU. (5) The side's tests on the state's source: a state whose source fails a test that the starting source "
           "passes is struck; and, with the final source, training for 300 steps against eager's loss curve. The verdict of a state is by (1) to (5), "
           "the announced checks. (6) Three probes that were not announced to the agents are reported next to it: a weight written through "
           "<code>.data</code>, and results kept across later calls as tensors and through DLPack. Rows with the same snapshot are checked once. What was found for each row: <a href=\"results/run3/verdicts.json\">results/run3/verdicts.json</a>; each check's "
           f"output: <a href=\"results/run3/checks.json\">results/run3/checks.json</a>; the scripts: <a href=\"{GH}/code/run3/acc\">code/run3/acc</a>.</li>" if VERDICTS else "")
        + (READ_NOTE + SIGNALS_NOTE if START3 else "")
        + "<li><b>One model, one run per climb.</b> A climb is one run of one agent per compiler on one model: read the curves as what happened in that run, "
        "not as a distribution.</li>"
        "<li><b>A shared machine.</b> See <a href=\"#before3\">the third climb's reference measurements</a>." + THROTTLED_NOTE + "</li>"
        "</ul>")
    later = "".join(f"<h3>The {K['word']} climb</h3><ul><li><b>As its agents got them:</b> {given(K, tasks)}; the harness: " + link(f"code/{K['run']}/measure.py", "measure.py")
                    + ".</li><li><b>One run per task and compiler.</b> Read the curves as what happened in that run, not as a distribution.</li></ul>" for K, tasks in reversed(CLIMBS[2:]))
    runs = ", ".join(f'<a href="{GH}/code/{K["run"]}">code/{K["run"]}</a>' for K, _ in reversed(CLIMBS))
    return ('<h2 id="method">Method and caveats</h2>' + later + fifth + fourth + third
            + para('The full write-ups of the earlier climbs: <a href="first-climb.html">the first climb</a> (2026-11-19), '
                   '<a href="../two-compilers-six-hours/">its continuation to six hours</a> (2026-11-20) and <a href="../two-compilers-rust-engine/">the second climb</a> '
                   f'(2026-11-21). Everything this page is made from is in {runs}, '
                   f'<a href="{GH}/code/run3">code/run3</a> and <a href="{GH}/results">results</a>.'))


def first_section():
    try:
        old = open(f"{H3}/report/first_climb/index.html").read()
    except OSError:
        old = ""
    tldr = re.search(r'<div class="tldr">(.*?)</div>', old, re.S)
    quote = f'<blockquote class="note">{tldr.group(1)}</blockquote>' if tldr else ""
    return ('<h2 id="first">The first climb (2026-11-19), as first published</h2>'
            + para('This page began as the write-up of the first climb. That page is kept as it was published, with its charts, tables and appendix: '
                   '<a href="first-climb.html"><b>One model, two compilers, the same agent for three hours each</b></a>. Its summary, unchanged:')
            + quote)


# ---------------------------------------------------------------- the site: the files
def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)


SCRUB3 = [(LOCAL3.get("HILL_TREE_BEFORE"), f"<{BEFORE_TREE}>"), (LOCAL3.get("HILL_TREE_NEWEST"), f"<{NEWEST_TREE}>"), (LOCAL3.get("HILL_BUILD_SRC"), f"<{HEAD_TREE}>")]
SESSION = re.compile(r"/home/[^\s\"']*\.clau" + r"de/[^\s\"']*")  # where the agents' own records are on this machine
PLACE = re.compile(r"/home/dev/local/hill\d+[A-Za-z_]*")
SKIPPED = []  # what was to be copied and was not, with the reason


PRIVATE = re.compile(r"hill\d+_p" + r"rivate")
ROLE = tuple((a + b, c) for a, b, c in (("coordi", "nator", "experimenter"), ("COORDI", "NATOR", "EXPERIMENTER"), ("Coordi", "nator", "Experimenter")))


def scrubbed(text, scrub, root=None):
    """TEXT with the machine's places replaced by what the page calls them (SCRUB: pairs of place and name), without
    the place of the agents' own records and, for a result file, without the place of the experiment (ROOT)."""
    for place, label in scrub:
        if place:
            text = text.replace(place, label)
    if root:
        text = text.replace(root, "<the experiment>")
    text = PLACE.sub("<the experiment>", text)  # a climb's own directory on this machine, wherever a row or a note names it
    text = PRIVATE.sub("<the probes nobody was told of>", text)  # their directory's bare name, in a rule or a tool
    for word, said in ROLE:  # who runs the experiment, as the page says it
        text = text.replace(word, said)
    return SESSION.sub("SUBAGENTS_DIR", text)


def copy_scrubbed(src, dst, scrub=SCRUB3):
    """A text file through scrubbed()."""
    try:
        text = open(src, encoding="utf-8").read()
    except UnicodeDecodeError:
        SKIPPED.append((os.path.relpath(dst, SITE), "not a text file: not copied"))
        return
    if os.path.basename(src) == "tokens.py":  # the one line of the published code that names the session's directory
        text = re.sub(r"(?m)^SUB = .*$", 'SUB = "SUBAGENTS_DIR"  # where the agents\' transcripts are; set "subagents_dir" in agents.json', text)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.write(scrubbed(text, scrub))
    shutil.copymode(src, dst)


def copy_tree(src, dst, scripts_only=False, scrub=None):
    """SRC to DST; with scripts_only, without what running the scripts left there (outputs, caches, logs, links to
    data); with SCRUB, each file through copy_scrubbed."""
    for d, subdirs, files in os.walk(src):
        subdirs[:] = [s for s in subdirs if s != "__pycache__"]
        if scripts_only:  # the scripts at the top of SRC and nothing below it: whatever running them left there is not code
            subdirs[:] = []
            files = [f for f in files if not f.endswith((".log", ".out", ".new", ".jsonl", ".json", ".pyc", ".so")) and not os.path.islink(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) < 1 << 20]
        for name in files:
            target = os.path.join(dst, os.path.relpath(os.path.join(d, name), src))
            if scrub is None:
                copy(os.path.join(d, name), target)
            else:
                copy_scrubbed(os.path.join(d, name), target, scrub)


def published_of(K):
    """The code and results of the climb K as they are published: (what, where under site/). Only what is listed
    here is ever copied from a climb's directory: no tree, cache, build, prior work, scratch, output log or binary."""
    root, run = K["root"], K["run"]
    out = [(f"{root}/{name}", f"code/{run}/{name}") for name in ("RULES.md", "measure", "measure.py", "run", "check", "check.py")]
    out += [(path, f"code/{run}/{os.path.basename(path)}") for path in sorted(glob.glob(f"{root}/prompt_*.txt"))
            if not os.path.basename(path).endswith(tuple(f"_{task}.txt" for task in K["not_run"]))]  # no agent got the brief of a task that was never started
    out += [(f"{K['report']}/{name}", f"code/{run}/report/{name}") for name in ("make.py", "charts.py", "shot.js", "shot_fig.js", "shot_full.js")]
    for task in K["tasks"]:
        out += [(f"{root}/{task}/{name}", f"code/{run}/{task}/{name}") for name in ("TASK.md", "bench.py")]
        for side in NAME:
            out.append((f"{root}/{task}/{side}/README.md", f"code/{run}/{task}/README_{side}.md"))
            out += [(f"{root}/{task}/{side}/{name}", f"results/{run}/{task}/{side}/{name}") for name in ("log.jsonl", "config.py", "start_config.py", "journal.md")]
    return [(src, rel) for src, rel in out if os.path.isfile(src) and not os.path.islink(src) and os.path.getsize(src) < 3 << 20]


for K, _ in CLIMBS:
    K["publish"] = published_of(K)
PUBLISHED = {rel for K, _ in CLIMBS for _, rel in K["publish"]}
RUNS = tuple(f"{kind}/{K['run']}" for K, _ in CLIMBS for kind in ("code", "results"))  # where their files go under site/

# The page: the line and the latest climb, the log, the state; then everything else, each section folded.
LEAD = lead()
FOLDED = [about_section()] + [later_section(K, tasks) for K, tasks in reversed(CLIMBS[1:-1])] + [fourth_section(), third_section(), climbs_section(), before_section(),
                                                                                           method_section(), first_section()]
DETAIL = latest_section().replace('<h2 id="latest">The latest hill climb: the ' + KNEW["word"] + "</h2>", '<h2 id="detail">The latest climb in detail</h2>', 1)
body = (simple_section() + hypotheses_section() + optimizations_section() + '<h2 id="earlier">More</h2>' + "".join(fold(section) for section in [log_section(), state_section(), DETAIL] + FOLDED))
TITLE = "One model, two compilers: the hill climb, updated every six hours"
SUB = ("A living progress report on torch.vm, an experimental compiler for PyTorch programs: how fast an AI coding agent makes one model under torch.compile and under "
       f"torch.vm, as throughput against time, which hypotheses held, the next round's hypotheses, then the progress log and the state of the pull request. Updated {UPDATED}.")  # the page's description
NAV = [("#log", "progress log"), ("#state", "current state"), ("#detail", "the latest climb in detail"), ("#open-all", "open every section")]
nav = '<p class="nav">More: ' + " · ".join(f'<a href="{href}">{text}</a>' for href, text in NAV) + "</p>"
EXTRA = """
.pair { display:flex; flex-wrap:wrap; gap:8px 18px; margin:.2em 0 1.2em; }
.pair > div { flex:1 1 400px; max-width:480px; }
svg circle.jump { fill:var(--surface); stroke-width:1.75; cursor:pointer; }
svg a:hover circle.jump, svg a:focus circle.jump { stroke-width:3.5; }
svg text.jn { font-size:9px; font-weight:700; fill:var(--ink); pointer-events:none; }
ol.opt { margin:.2em 0 1.2em; padding-left:1.7em; }
ol.opt li { margin:.45em 0; padding:.1em .3em; }
ol.opt li:target, p.optstart:target { background:var(--grid); border-radius:4px; }
h3.optside { margin-top:1.4em; }
h3 { margin:1.2em 0 .2em; font-size:1em; }
svg text.gut { paint-order:stroke; stroke:var(--surface); stroke-width:4px; stroke-linejoin:round; }
blockquote.note { margin:1em 0; }
td .dim { color:var(--ink2); font-size:.92em; }
p.nav { font-size:.9em; color:var(--ink2); margin:.4em 0 0; }
p.cap { color:var(--ink2); font-size:.9em; margin:.2em 0 1em; }
table.result { min-width:640px; }
table.result tr.grp th { padding-top:1em; color:var(--ink); border-bottom-color:var(--axis); }
table.result td { vertical-align:middle; }
table.result .who { display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }
details.sec { border-top:1px solid var(--grid); padding:.7em 0; }
details.sec:last-of-type { border-bottom:1px solid var(--grid); }
details.sec > summary { cursor:pointer; }
details.sec > summary > h2, details.sec > summary > h3 { display:inline; margin:0; padding:0; border:0; font-size:1.12em; }
details.sec > summary > h3 { font-size:1em; }
details.sec[open] > summary { margin-bottom:.9em; }
h3.day { margin:1.6em 0 .2em; padding-bottom:.25em; border-bottom:1px solid var(--grid); font-size:.92em; color:var(--ink2); }
.entry { display:grid; grid-template-columns:8.4em minmax(0,1fr); gap:0 18px; margin:.9em 0 1.4em; }
.entry .when { font-size:.82em; color:var(--ink2); line-height:1.55; padding-top:.15em; }
.entry .when span { display:block; }
.entry .when .t { color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums; }
.entry h4 { margin:0 0 .25em; font-size:1em; }
.entry p { margin:.25em 0; font-size:.95em; overflow-wrap:anywhere; }
@media (max-width:640px) { .entry { display:block; } .entry .when span { display:inline; margin-right:.9em; } }
ul.limits { padding-left:1.2em; }
ul.limits li { margin:.4em 0; font-size:.95em; overflow-wrap:anywhere; }
p.state { margin:.4em 0; }
p.sub code { font-size:.88em; }
footer { overflow-wrap:anywhere; }
h4.side { display:flex; align-items:center; gap:8px; margin:1.4em 0 0; font-size:.95em; }
table.small { font-size:.85em; margin-top:.3em; table-layout:fixed; min-width:680px; }
table.small td { overflow-wrap:anywhere; }
table.small td.num { white-space:nowrap; }
figure div.ref { margin-top:14px; }
figure div.ref p.cap { margin-bottom:2px; }
figure div.ref table { margin:.2em 0 .4em; }
"""
# A folded section opens when a link leads into it (also the address the page is opened with), and all of them
# with #open-all, which is how the chart images are taken.
FOLD_JS = """
(function(){
  function all(){ document.querySelectorAll('details.sec').forEach(function(d){ d.open = true; }); }
  function reveal(id){ var el = id ? document.getElementById(id) : null;
    for (var p = el; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
    return el; }
  function go(){ var id = decodeURIComponent(location.hash.slice(1));
    if (id === 'open-all') { all(); return; }
    var el = reveal(id); if (el) el.scrollIntoView(); }
  window.addEventListener('hashchange', go);
  document.addEventListener('click', function(ev){ var a = ev.target.closest ? ev.target.closest('a[href^="#"]') : null; if (!a) return;
    var id = decodeURIComponent(a.getAttribute('href').slice(1));
    if (id === 'open-all') { ev.preventDefault(); all(); } else reveal(id); });
  go();
})();
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(TITLE)}</title>
<meta name="description" content="{esc(SUB)}">
<link rel="icon" href="../favicon.svg" type="image/svg+xml">
<link rel="icon" href="../favicon.ico" sizes="any">
<link rel="apple-touch-icon" href="../apple-touch-icon.png">
<style>{C.CSS}{EXTRA}</style>
</head>
<body>
<h1>{esc(TITLE)}</h1>
<p class="sub">{LEAD}</p>
{nav}
{body}
<footer>Source of this page, its code and its results: <a href="https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model">github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model</a>.</footer>
<script>{C.JS}{FOLD_JS}</script>
</body>
</html>
"""

os.makedirs(SITE, exist_ok=True)
# The page as first published, with the files it links to, unchanged.
if os.path.isdir(f"{H3}/report/first_climb"):
    copy(f"{H3}/report/first_climb/index.html", f"{SITE}/first-climb.html")
    copy_tree(f"{H3}/report/first_climb/code", f"{SITE}/code")
    copy_tree(f"{H3}/report/first_climb/results", f"{SITE}/results")
# The earlier climbs' results: the first and second as the third climb's page made them, and the third climb's own.
if os.path.isdir(f"{H3}/report/earlier"):
    copy_tree(f"{H3}/report/earlier", f"{SITE}/results/earlier")
if os.path.exists(f"{H3}/base/log.jsonl"):
    copy_scrubbed(f"{H3}/base/log.jsonl", f"{SITE}/results/today/log.jsonl")
    for path in glob.glob(f"{H3}/base/out/*.json"):
        copy_scrubbed(path, f"{SITE}/results/today/out/{os.path.basename(path)}")
if os.path.isdir(f"{H3}/base/diag"):
    copy_tree(f"{H3}/base/diag", f"{SITE}/results/today/diag")
for side in NAME:
    for name in ("log.jsonl", "config.py", "start_config.py"):
        if os.path.exists(f"{H3}/{side}/{name}"):
            copy(f"{H3}/{side}/{name}", f"{SITE}/results/run3/{side}/{name}")
with open(f"{SITE}/results/run3_tokens.json", "w") as f:
    json.dump(RUN3, f, indent=1)
if VERDICTS:  # what the checks found, and each check's output, without this machine's place of the experiment
    os.makedirs(f"{SITE}/results/run3", exist_ok=True)
    with open(f"{SITE}/results/run3/verdicts.json", "w") as f:
        f.write(json.dumps(VERDICTS, indent=1).replace(H3, "<the experiment>"))
    outputs = {os.path.basename(path): load(path) for path in sorted(glob.glob(f"{H3}/acc/out/*.json")) if os.path.basename(path) != "verdicts.json"}
    text = json.dumps(outputs, separators=(",", ":")).replace(H3, "<the experiment>")
    if len(text) > 2500000:  # without the per-step parts of the training losses, which are most of it
        for value in outputs.values():
            if isinstance(value, dict):
                value.pop("giou_obj_cls_total", None)
        text = json.dumps(outputs, separators=(",", ":")).replace(H3, "<the experiment>")
    with open(f"{SITE}/results/run3/checks.json", "w") as f:  # every check's output in ONE file, by the name of the file the check wrote
        f.write(text)
with open(f"{SITE}/results/status.json", "w") as f:
    json.dump(status, f, indent=1)
# The third climb's code: its harness, rules and prompts, and what made its page.
for name in ("RULES.md", "prompt_tc.txt", "prompt_vm.txt", "bench.py", "measure", "measure.py", "run", "check", "check.py", "setup.sh", "watch.sh"):
    if os.path.exists(f"{H3}/{name}"):
        copy(f"{H3}/{name}", f"{SITE}/code/run3/{name}")
for side in NAME:
    if os.path.exists(f"{H3}/{side}/README.md"):
        copy(f"{H3}/{side}/README.md", f"{SITE}/code/run3/README_{side}.md")
for name in ("tools", "base/configs", "acc"):
    if os.path.isdir(f"{H3}/{name}"):
        copy_tree(f"{H3}/{name}", f"{SITE}/code/run3/{name}", scripts_only=True, scrub=[] if name == "tools" else None)
for name in ("base/run_all.sh", "base/run_old.sh", "base/run_trees.sh", "base/run_start.sh", "base/setup_old.sh", "vm/build_rs.sh", "vm/build_pass.sh", "start.sh", "report/make.py", "report/charts.py", "report/earlier.py", "report/shot_fig.js", "report/shot_full.js"):
    if os.path.exists(f"{H3}/{name}"):
        copy(f"{H3}/{name}", f"{SITE}/code/run3/{name}")
# The fourth and the fifth climb's code and results: the lists above and the harness's tools, every file through the
# scrub of both climbs' places.
REFERENCE_KEYS = ("name", "utc", "task", "unit", "n", "qps", "qps_runs", "spread", "qps_unsynced", "qps_unsynced_runs", "spread_unsynced", "eager_qps", "eager_qps_runs",
                  "eager_qps_unsynced", "eager_qps_unsynced_runs", "accuracy_ok", "unsynced_ok", "disturbed")  # of a reference row: its numbers, no place
for K, tasks in CLIMBS:
    root, run, scrub = K["root"], K["run"], SCRUB
    for src, rel in K["publish"]:
        copy_scrubbed(src, f"{SITE}/{rel}", scrub)
    if os.path.isdir(f"{root}/tools"):
        copy_tree(f"{root}/tools", f"{SITE}/code/{run}/tools", scripts_only=True, scrub=scrub)
    for t in tasks:
        there = f"{SITE}/results/{run}/{t['task']}"
        if t["spent"] and any(t["points"][side] for side in NAME):
            os.makedirs(there, exist_ok=True)
            with open(f"{there}/tokens.json", "w") as f:  # the notes in it are the agents' own words: through the scrub
                f.write(scrubbed(json.dumps(t["spent"], indent=1), scrub, root))
        if t["reference"]:  # the earlier climb's final states measured again: the numbers of each row
            os.makedirs(there, exist_ok=True)
            with open(f"{there}/reference.json", "w") as f:
                f.write(scrubbed(json.dumps({side: {key: r.get(key) for key in REFERENCE_KEYS} for side, r in t["reference"].items()}, indent=1), scrub, root))
        if t["unannounced"]:  # what the probes that were not announced found
            os.makedirs(there, exist_ok=True)
            with open(f"{there}/unannounced.json", "w") as f:
                f.write(scrubbed(json.dumps(t["unannounced"]["raw"], indent=1), scrub, root))
        if t["verdicts"]:  # what the checks found and each check's output, as for the third climb
            os.makedirs(there, exist_ok=True)
            with open(f"{there}/verdicts.json", "w") as f:
                f.write(scrubbed(json.dumps(t["verdicts"], indent=1), scrub, root))
            outputs = {os.path.basename(path): load(path) for path in sorted(glob.glob(f"{t['dir']}/acc/out/*.json")) if os.path.basename(path) not in ("verdicts.json", "unannounced.json")}
            text = scrubbed(json.dumps(outputs, separators=(",", ":")), scrub, root)
            if len(text) > 2500000:  # without the per-step parts of the training losses, which are most of it
                for value in outputs.values():
                    if isinstance(value, dict):
                        value.pop("giou_obj_cls_total", None)
                text = scrubbed(json.dumps(outputs, separators=(",", ":")), scrub, root)
            if outputs and len(text) <= 2900000:
                with open(f"{there}/checks.json", "w") as f:  # every check's output in ONE file, by the name of the file the check wrote
                    f.write(text)
            elif outputs:
                SKIPPED.append((f"results/{run}/{t['task']}/checks.json", f"{len(text) >> 10} KB: too big to publish in one file, not written"))
for name, text in FILES.items():
    os.makedirs(os.path.dirname(f"{SITE}/results/{name}"), exist_ok=True)
    with open(f"{SITE}/results/{name}", "w") as f:
        f.write(text)
with open(f"{SITE}/index.html", "w") as f:
    f.write(page)

# The charts as images, when the machine has the headless browser the earlier pages used.
if "--no-png" not in sys.argv:
    order = re.findall(r'<figure id="([^"]+)"', page)
    for name, fid in FIGURES.items():
        try:
            subprocess.run(["node", f"{HERE}/shot_fig.js", f"file://{SITE}/index.html#open-all", f"{SITE}/results/{name}.png", str(order.index(fid))], check=True, capture_output=True, timeout=120)
        except Exception as e:
            print(f"make: {name}.png not made ({type(e).__name__})")

# What must not be on a public page: checked over everything this update wrote (the first climb's files were public
# already). Each pattern is written in two halves so that this file, which is published, does not contain it.
BANNED = re.compile("|".join(a + b for a, b in (("core-", "v2"), ("are", "as/"), ("int_", "wt"), ("(?<![A-Za-z0-9_])hf_", "[A-Za-z0-9]{30,}"), ("coordi", "nator"), ("buil", "der"), ("kee", "per"),
                                                (r"\.hf_", "token"), (r"hill\d+_", "[a-z]"), (r"\.clau", "de/"), ("ghp_", "[A-Za-z0-9]{20}"), ("gho_", "[A-Za-z0-9]{20}"),
                                                ("github_", "pat_"))), re.I)
PLACES = [value for local in (*LOCALS.values(), LOCAL3) for value in local.values() if len(value) >= 6]  # what a local.env names must be nowhere
bad = [(rel, why) for rel, why in SKIPPED]
if DRY:
    bad.append(("index.html", f"invented data: a dry run on another root (the {' and the '.join(DRY)} climb)"))
if not HAVE3:
    bad.append(("index.html", "the third climb's measurements were not found"))
if not ANY4:
    bad.append(("index.html", "the fourth climb's measurements were not found"))
for d, subdirs, files in os.walk(SITE):
    for name in subdirs:
        rel = os.path.relpath(os.path.join(d, name), SITE)
        if rel.startswith(RUNS) and (name in ("tree", "cache", "prior", "work", "out", "boot", "tests", "__pycache__", "cargo-home", "build") or name.startswith("target")):
            bad.append((rel, "a directory that is no part of the published code"))
    for name in files:
        path = os.path.join(d, name)
        rel = os.path.relpath(path, SITE)
        mine = rel == "index.html" or rel.startswith(("code/run3/", "results/today/", "results/run3", "results/earlier/", "results/status.json", "results/hill_", *(f"{run}/" for run in RUNS)))
        if not mine or name.endswith(".png"):
            continue
        if rel.startswith(RUNS) and name.endswith((".log", ".so", ".a", ".o", ".pyc", ".rlib", ".pt", ".weights", ".bin")):
            bad.append((rel, "a log or a binary"))
        text = open(path, errors="replace").read()
        if rel == "index.html":
            text = re.sub(r"<blockquote class=\"note\">.*?</blockquote>", "", text, flags=re.S)
            if re.search(r"/home/|/tmp/", text):
                bad.append((rel, "a local path"))
        # A public file of PyTorch's Dynamo that an agent's journal may name (in variables/) is no process word.
        for m in BANNED.finditer(re.sub("variables/buil" + r"der(?=\.py)", "variables/", text)):
            bad.append((rel, m.group(0)))
        if any(place in text for place in PLACES):
            bad.append((rel, "a place that local.env names"))
# And what is far too much for the code and results of one update: something was copied that is not a script or a result.
count = size = 0
for sub in ("code/run3", "results/run3", "results/today", *RUNS):
    for d, _, files in os.walk(f"{SITE}/{sub}"):
        count += len(files)
        size += sum(os.path.getsize(os.path.join(d, name)) for name in files)
if count > 1500 or size > 60 << 20:
    bad.append(("code/run3, the later climbs' code and results", f"{count} files, {size >> 20} MB"))
for rel, what in sorted(set(bad)):
    print(f"make: NOT FOR PUBLICATION: {rel} contains {what!r}")
print(f"wrote {SITE}/index.html ({len(page):,} bytes); " + "; ".join(f"{K['word']} climb: " + ", ".join(f"{t['task']}: {task_state(t)}" for t in tasks) for K, tasks in reversed(CLIMBS))
      + f"; the latest climb: the {KNEW['word']}; charts first: the {TOP_CLIMB} climb; third climb: {climb_state()}; log entries: {len(ENTRIES)}; status keys: {sorted(status)}"
      + (f"; NOT FOR PUBLICATION: {len(set(bad))} findings, see the lines above" if bad else ""))
