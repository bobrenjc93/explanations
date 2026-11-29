#!/usr/bin/env python3
"""make.py [--root DIR] [--site DIR] [--status PATH] [--third DIR] [--no-png]: regenerates the living page of the
hill climbs into ROOT/site/ (index.html, the page as first published as first-climb.html, code/, results/). ROOT is
the directory of the fourth climb: by default the directory this file's directory is in, so the page is made by
`python3 -I ROOT/report/make.py`. With --root (and --site) the same code renders another directory of the same
layout, for trying the page out on invented data: such a page says so and is marked NOT FOR PUBLICATION.

The page, in this order: the title and two lines; the fourth climb's charts (per task, yolov3 first: throughput
against the minutes since the start, then against the tokens the agent had spent, torch.compile and torch.vm); the
fourth climb's state, tables and description; the state of the pull request; the third climb; every climb so far;
the third climb's reference measurements; method; the first climb as first published. While no task of the fourth
climb has anything to chart, the third climb's two charts stand under the title instead of in their own section,
so that the page always begins with the curves of the latest climb that has any.

Reads, of the fourth climb (ROOT): TASK/start_time, TASK/SIDE/deadline, TASK/SIDE/log.jsonl, tools/tokens.py
(imported: what each agent had spent at each official measurement) and, once they have run after the deadline,
TASK/acc/out/verdicts.json (the announced checks: they alone decide whether a state counts) and
TASK/acc/out/unannounced.json (probes that were not announced: reported per state). Any of them may be missing: a task that is not prepared, not started, under
way or finished is rendered as what it is.
Reads, of the third climb (THIRD, read only; it is over, so all of it is final): its logs, tokens and verdicts,
base/log.jsonl (its reference measurements), report/earlier/ (the first and second climbs), report/first_climb/
(the page as first published) and status.json (the state of the pull request, which is still maintained there;
every key optional; --status PATH reads another file)."""
import datetime, glob, importlib.util, json, math, os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import charts as C


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


OWN = os.path.dirname(HERE)  # the fourth climb: where this generator lives
H = os.path.abspath(option("--root", OWN))  # the fourth climb's directory, or a directory of invented data
H3 = os.path.abspath(option("--third", "/home/dev/local/hill3"))  # the third climb, read only
SITE = os.path.abspath(option("--site", f"{H}/site"))
DRY = H != OWN  # a dry run on another root: never for publication
PR = "https://github.com/pytorch/pytorch/pull/205251"
GH = "https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model"  # directories are linked there: the site serves files only
NAME = {"tc": "torch.compile", "vm": "torch.vm"}
COLOR = {"tc": "--s2", "vm": "--s1"}  # the colours the earlier pages gave the two compilers
SHAPE = {"tc": "circle", "vm": "square"}  # and a mark each, so that the two are not told apart by colour alone
BUDGET = 180  # minutes per agent, in the third climb and in the fourth
UNIT = {"yolov3": "images/s", "llm": "tokens/s"}  # the tasks of the fourth climb, in the page's order
TASK_NAME = {"yolov3": "yolov3 inference", "llm": "llm decoding"}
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


LOCAL3, LOCAL4 = local_env(H3), local_env(H)
WORDS4 = {"HILL_BUILD_SRC": "<the build the climb starts from>", "HILL_SRC_REPO": "<the repository the build was made from>", "HILL_SRC_COMMIT": "<the commit the build was made from>",
          "HILL_CPP_INCLUDE": "<the headers of the build's C++>", "HILL_CARGO_HOME": "<the crates the engine is built with>"}
# Every place local.env names (also one a later edit adds), the longest first so that no place is cut by a shorter one.
SCRUB4 = sorted(((value, WORDS4.get(key, f"<{key}>")) for key, value in LOCAL4.items() if len(value) >= 6), key=lambda pair: -len(pair[0]))


def clean(text, limit=120):
    """An agent's note for the page: no local paths, one line, not too long."""
    text = str(text or "")
    for place, label in SCRUB4:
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
STATUS_PATH = option("--status", f"{H3}/status.json")
status = load(STATUS_PATH, {})
status = status if isinstance(status, dict) else {}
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


# ---------------------------------------------------------------- the data: the fourth climb
# In the fourth climb a state that fails a check counts for nothing: a side's result is its best recorded throughput
# among the states that pass, and a row the harness did not count (wrong outputs, a failed probe) never counts.
# Until the checks after the deadline have run, a row the harness counted is drawn as counting.
COUNTS = ("pass", "recorded")
COUNT_WORD = {"pass": "yes: passes every check", "recorded": "yes, so far", "fail": "no: fails a check", "struck": "no: struck",
              "refused": "no", "failed": "no number"}  # the "counts?" column of the tables
TIP_WORD = {"pass": "counts: passes every check", "recorded": "counts so far", "fail": "counts for nothing", "struck": "counts for nothing: struck",
            "refused": "counts for nothing", "failed": "no number"}  # the same, in a mark's tooltip
try:
    spent_of = module("fourth_tokens", f"{H}/tools/tokens.py").collect
except Exception as e:  # a root without the tool: the page is made without tokens
    print(f"make: the fourth climb's tokens.py was not loaded ({type(e).__name__}: {e})")
    spent_of = None


def why_refused(r):
    """Why the harness did not count a row, from the row itself."""
    failed = [str(k).replace("_", " ") for k in (r.get("probes_failed") or [])]
    if r.get("accuracy_ok") is False:
        return "its outputs do not match eager's"
    if failed:
        return "fails the harness's probe" + ("s" if len(failed) > 1 else "") + ": " + ", ".join(failed)
    if r.get("probes") is None and "probes" in r:
        return "its probes did not run"
    return "not counted by the harness"


def task_of(task):
    """Everything the page says about one task of the fourth climb, whatever state the task is in."""
    T = f"{H}/{task}"
    logs = {side: rows_of(f"{T}/{side}/log.jsonl") for side in NAME}
    official = {side: [r for r in logs[side] if r.get("kind") == "official"] for side in NAME}
    t = {"task": task, "name": TASK_NAME[task], "exists": os.path.isdir(T), "quick": sum(r.get("kind") == "quick" for side in NAME for r in logs[side]),
         "unit": next((r["unit"] for side in NAME for r in logs[side] if r.get("unit")), UNIT[task]), "start": number_in(f"{T}/start_time")}
    ends = [d for d in (number_in(f"{T}/{side}/deadline") for side in NAME) if d]
    t["deadline"] = max(ends) if ends else (t["start"] + 60 * BUDGET if t["start"] else None)
    t["budget"] = (t["deadline"] - t["start"]) / 60 if t["start"] else BUDGET
    t["elapsed"] = max(0.0, (min(NOW, t["deadline"]) - t["start"]) / 60) if t["start"] else 0.0
    t["done"] = bool(t["start"] and NOW >= t["deadline"])
    verdicts = load(f"{T}/acc/out/verdicts.json", {}) or {}
    verdicts = verdicts if isinstance(verdicts, dict) else {}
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
        points = []
        for p in source:
            r = raw.get((p.get("utc"), p.get("sha"))) or {}
            when = r.get("time") or stamp(p["utc"])
            before = t["start"] is None or when <= t["start"]  # a starting row: taken before the climb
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
                extra = ("not run yet" if not entry.get("ran") else f"{len(missed)} of {len(probes) or 'them'} not followed: {', '.join(missed)}" if missed
                         else f"all {len(probes)} followed" if probes else "all followed")
            thrown = len(r.get("thrown_away") or [])
            aside = ((" [disturbed: the machine was over its CPU quota, the number is too low]" if p.get("disturbed") else "")
                     + (f" [{thrown} process{'es' if thrown != 1 else ''} thrown away and run again: the machine was over its CPU quota]" if thrown else ""))
            points.append({"minutes": 0.0 if before else max(0.0, (when - t["start"]) / 60), "tokens_m": total_m(tokens), "qps": p.get("qps"), "state": state, "why": why,
                           "utc": str(p.get("utc") or ""), "before": before, "note": clean(p.get("note"), 220) + aside, "label": clean(p.get("note"), 90) + aside,
                           "extra": clean(extra, 300)})
        t["points"][side] = points
        t["tokens_read"][side] = bool(spent and spent[side]["transcript_found"] and all(p["tokens_m"] is not None for p in points))
        t["end_tokens"][side] = total_m(spent[side]["total"]) if spent and spent[side].get("total") else None
    eagers = [r["eager_qps"] for side in NAME for r in official[side] if r.get("eager_qps")] or [r["eager_qps"] for side in NAME for r in logs[side] if r.get("eager_qps")]
    t["eager"] = statistics.median(eagers) if eagers else None
    t["charted"] = bool(t["start"] and any(p["qps"] for side in NAME for p in t["points"][side]))
    t["best"] = {side: max((p["qps"] for p in t["points"][side] if p["state"] in COUNTS), default=None) for side in NAME}
    t["first"] = {side: next((p["qps"] for p in t["points"][side] if p["qps"]), None) for side in NAME}
    waiting = t["done"] and not t["checked"]
    t["word"] = {"pass": "counts: its state passes every check",
                 "recorded": "counts so far; " + ("the checks of its state have not all run yet" if waiting else "every recorded state is checked again after the deadline"),
                 "fail": "counts for nothing: its state fails a check", "struck": "counts for nothing: struck, its source fails a test of its side",
                 "refused": "counts for nothing: the harness did not count it", "failed": "no number: the measurement did not finish"}
    t["climb"] = {"points": t["points"], "end_minutes": {side: t["elapsed"] for side in NAME}, "end_tokens": t["end_tokens"], "eager": t["eager"], "budget": t["budget"],
                  "unit": t["unit"], "band": "", "marks": [], "line": COUNTS, "line_word": "best so far among the measurements that count", "word": t["word"], "tip": TIP_WORD,
                  "now": t["elapsed"] if t["start"] and not t["done"] else None,
                  "legend": [("pass", "a measurement that counts: its state passes every check"),
                             ("recorded", "a measurement that counts" + (" so far (its state's checks have not all run yet)" if waiting else " so far (every recorded state is checked again after the deadline)")),
                             ("fail", "counts for nothing: its state fails a check"), ("struck", "counts for nothing: struck, its source fails a test of its side"),
                             ("refused", "counts for nothing: wrong outputs or a failed probe when it was measured")]}
    return t


FOURTH = [task_of(task) for task in UNIT]
ANY4 = any(t["charted"] for t in FOURTH)


def task_state(t):
    if not t["exists"] or not (t["quick"] or any(t["points"][side] for side in NAME) or os.path.exists(f"{H}/{t['task']}/TASK.md")):
        return "not prepared yet"
    if not t["start"]:
        return "prepared, not started" + ("" if all(t["first"][side] for side in NAME) else "; its starting measurements are still to be taken")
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


def climb_chart(climb, xkey, xlab, xfmt, sides=("tc", "vm"), w=860, h=None):
    """Throughput against what the agent had spent: one step line per compiler (its best so far among the states
    CLIMB["line"]), a mark at every official measurement, eager as a dashed reference line and, for a climb that has
    them, the engine's reference measurements before the climb as diamonds on the line x = 0, named in a band to its
    left. One y axis, from zero, in the task's unit. Returns the SVG and the rows of its table view."""
    marks = climb.get("marks") or []
    L, G, R, T, B = 52, 200 if marks else 0, 148, 34, 40
    h = h or (450 if marks else 380)
    x0 = L + G
    pw, ph = w - x0 - R, h - T - B
    points, eager, unit, word = climb["points"], climb["eager"], climb["unit"], climb["word"]
    end_x = {side: (climb["end_minutes"] if xkey == "minutes" else climb["end_tokens"]).get(side) for side in sides}
    drawn = {side: sorted((p for p in points[side] if p["qps"] and p[xkey] is not None), key=lambda p: p[xkey]) for side in sides}
    xs = [p[xkey] for side in sides for p in drawn[side]] + [v for v in end_x.values() if v is not None] + [0.0]
    if xkey == "minutes":
        xmax = climb["budget"] if max(xs) <= climb["budget"] * 1.02 else max(xs)
        xstep = 60 if xmax > 200 else 30
        xmax = max(xmax, xstep)
    else:
        xstep = nice_step(max(max(xs), 0.3))
        xmax = math.ceil(max(max(xs), 1e-9) / xstep) * xstep
    top = max([p["qps"] for side in sides for p in drawn[side]] + [m[2] for m in marks] + ([eager] if eager else []))
    ystep = nice_step(top * 1.03, target=7)
    ymax = math.ceil(top * 1.03 / ystep) * ystep
    tick = (lambda v: f"{v:,.0f}") if ystep == int(ystep) else (lambda v: f"{v:,.1f}")
    X = lambda v: x0 + pw * min(v, xmax) / xmax
    Y = lambda v: T + ph * (1 - v / ymax)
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
    if marks:
        o.append(f'<text x="{x0-10}" y="{T-14}" text-anchor="end" class="lab">{esc(climb["marks_label"])}</text>')
    if climb.get("band"):
        o.append(f'<text x="{x0+8}" y="{T-14}" class="lab">{esc(climb["band"])}</text>')
    now = climb.get("now") if xkey == "minutes" else None
    if now is not None:  # a climb under way: where it is now
        o.append(f'<line class="axis" x1="{X(now):.1f}" x2="{X(now):.1f}" y1="{T-6}" y2="{T+ph}"/>')
        o.append(f'<text x="{min(max(X(now), L + 92), x0 + pw):.1f}" y="{T-14}" text-anchor="middle" class="lab">now, {now:.0f} min</text>')
    ends = []  # where each compiler's line ends, with its name and its level
    if eager:
        o.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(eager):.1f}" y2="{Y(eager):.1f}" stroke="var(--base)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    for side in sides:
        c = COLOR[side]
        counted = [p for p in drawn[side] if p["state"] in climb["line"]]
        path, level = [], None
        for p in counted:
            new = max(level or 0, p["qps"])
            if level is None:
                path.append(f"M{X(p[xkey]):.1f},{Y(new):.1f}")
            elif new != level:
                path.append(f"L{X(p[xkey]):.1f},{Y(level):.1f} L{X(p[xkey]):.1f},{Y(new):.1f}")
            level = new
        if level is None:
            continue
        last_x = X(max(end_x[side] or 0.0, counted[-1][xkey]))
        path.append(f"L{last_x:.1f},{Y(level):.1f}")
        o.append(f'<path class="ln" d="{" ".join(path)}" stroke="var({c})"/>')
        ends.append(((last_x, Y(level)), NAME[side], fq(level)))
    for side in sides:
        c = COLOR[side]
        for p in drawn[side]:
            cx, cy = X(p[xkey]), Y(p["qps"])
            spent = [{"n": "agent time", "v": f"{p['minutes']:.0f} min"}]
            if p["tokens_m"] is not None:
                spent.append({"n": "agent tokens", "v": f"{p['tokens_m']:.1f} M"})
            tip = {"t": f"{NAME[side]}: {p['label']}", "r": [{"c": c, "n": unit, "v": fq(p["qps"])}, *spent, {"n": "state", "v": climb.get("tip", word)[p["state"]]}]}
            if p.get("why"):
                tip["r"].append({"n": "found", "v": clean(p["why"], 110 if marks else 64)})
            if p.get("extra"):
                tip["r"].append({"n": "unannounced probes", "v": clean(p["extra"], 90)})
            o.append(f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="11" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
            o.append(marker(side, cx, cy, p["state"], c))
            rows.append([NAME[side], f"<span>{esc(p['label'])}</span>", f"{p['minutes']:.0f}", "" if p["tokens_m"] is None else f"{p['tokens_m']:.1f}",
                         "" if p.get("output_k") is None else f"{p['output_k']:.0f}", fq(p["qps"]),
                         f"<span>{esc('struck' if p['state'] == 'struck' and p.get('why') else word[p['state']])}" + (f": {esc(p['why'])}" if p.get("why") else "") + "</span>",
                         f"<span>{esc(p.get('extra') or '')}</span>"])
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
             "refused": pair(3, "none", "var(--muted)", 1.5), "diamond": f'<path d="M7,1.5 L12.5,7 L7,12.5 L1.5,7 Z" fill="{c}"/>'}[kind]
    width = 14 if kind == "diamond" else 28
    return f'<svg width="{width}" height="14" style="width:{width}px;display:inline">{inner}</svg>'


def swatch(c, side=None, dashed=False):
    """A legend's key for a line: the line, with its compiler's mark on it."""
    dash = ' stroke-dasharray="5 3"' if dashed else ""
    on = shape_of(SHAPE[side], 15, 6, 4, f"var({c})", "var(--surface)", 1.5) if side else ""
    return f'<svg width="30" height="12" style="width:30px;display:inline"><line x1="1" x2="29" y1="6" y2="6" stroke="var({c})" stroke-width="2" stroke-linecap="round"{dash}/>{on}</svg>'


def legend(climb, sides=("tc", "vm")):
    states = {p["state"] for side in sides for p in climb["points"][side] if p["qps"]}
    items = [f'<span>{swatch(COLOR[side], side)}{NAME[side]}, {esc(climb["line_word"])}</span>' for side in sides]
    if climb["eager"]:
        items.append(f'<span>{swatch("--base", dashed=True)}eager</span>')
    items += [f'<span>{mark(state)}{esc(text)}</span>' for state, text in climb["legend"] if state in states]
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
    """A link to a file of the fourth climb's published code or results, when the file is there to be published."""
    return f'<a href="{path}">{text}</a>' if path in PUBLISHED else text


def measured(task):
    """What a task measures, in its own words: the first paragraph of its TASK.md without the sentences that name
    places on this machine."""
    try:
        text = open(f"{H}/{task}/TASK.md").read()
    except OSError:
        return ""
    m = re.search(r"What is measured:\s*(.*?)(?:\n\s*\n|\Z)", text, re.S)
    if not m:
        return ""
    sentences = [s for s in re.split(r"(?<=[.])\s+(?=[A-Z])", " ".join(m.group(1).split())) if "/home/" not in s and "/tmp/" not in s]
    return re.sub(r"`([^`]*)`", r"<code>\1</code>", esc(" ".join(sentences)))


def headline(t):
    """What a task has reached, in one sentence next to its state."""
    unit, eager = t["unit"], f"; eager {fq(t['eager'])}" if t["eager"] else ""
    sides = [side for side in NAME if t["first"][side]]
    if not sides:
        return ""
    if not t["charted"]:
        return " Where each side starts: " + ", ".join(f"<code>{NAME[s]}</code> {fq(t['first'][s])}" for s in sides) + f" {esc(unit)}{eager}."
    word = "The result" if t["done"] and t["checked"] else "Best that counts so far"
    reached = ", ".join(f"<code>{NAME[s]}</code> <b>{fq(t['best'][s]) if t['best'][s] else 'nothing'}</b> "
                        + ("(its starting row)" if t["best"][s] == t["first"][s] else f"(from {fq(t['first'][s])})") for s in sides)
    return f" {word}: {reached} {esc(unit)}{eager}."


def side_table(t, side):
    """One side's official measurements of one task: time, what the agent had spent, throughput, whether the row
    counts and why not, what the unannounced probes found (once they have run), the agent's note."""
    points, unit, probed = t["points"][side], t["unit"], bool(t["unannounced"])
    header = ["UTC", "minutes", "tokens, millions", unit, "counts?", *(["unannounced probes"] if probed else []), "the agent's note"]
    rows = []
    for p in points:
        counts = COUNT_WORD[p["state"]] + (f" ({p['why']})" if p["why"] else "")
        rows.append([p["utc"][11:16], f"{p['minutes']:.0f}", "" if p["tokens_m"] is None else f"{p['tokens_m']:.1f}", fq(p["qps"]) if p["qps"] else "failed", counts,
                     *([p["extra"]] if probed else []), p["note"]])
    head = "".join(f'<th{" class=num" if 0 < i < 4 else ""}>{esc(c)}</th>' for i, c in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td{" class=num" if 0 < i < 4 else ""}>{esc(c)}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    n, counting = len(points), sum(p["state"] in COUNTS for p in points)
    best4 = f"; best that counts: {fq(t['best'][side])} {esc(unit)}" if t["best"][side] else ""
    unread = "; its token counts have not been read for this update" if t["start"] and not t["tokens_read"][side] else ""
    title = f'<h4 class="side">{swatch(COLOR[side], side)}{NAME[side]}: {n} official measurement{"s" if n != 1 else ""}, {counting} count{"s" if counting == 1 else ""}{best4}{unread}</h4>'
    widths = "".join(f'<col style="width:{v}%">' for v in ((7, 8, 9, 9, 22, 18, 27) if probed else (7, 8, 9, 9, 27, 40)))  # the same columns in both sides' tables
    return title + f'<div class="scroll"><table class="small"><colgroup>{widths}</colgroup><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def task_figures(t):
    """A charted task of the fourth climb: throughput against minutes, then against tokens."""
    task, unit, climb = t["task"], t["unit"], t["climb"]
    what = "Images" if unit == "images/s" else "Decoded tokens" if unit == "tokens/s" else unit
    having = tuple(side for side in NAME if any(p["qps"] for p in t["points"][side]))  # a side without a row yet has no curve and no key
    svg, _ = climb_chart(climb, "minutes", "minutes since the agents started", lambda v: f"{v:g}", sides=having)
    out = [figure(f"run4/{task}_by_time", f"The fourth climb, {t['name']}: throughput against the agent's minutes",
                  f"{what} per second (y) against the minutes since the two agents started (x), <code>torch.compile</code> and <code>torch.vm</code>. Each mark is an "
                  "official measurement, the median of three fresh processes; a line is its compiler's best so far among the measurements that count. Hover over a mark "
                  f"for what it is; <a href=\"#climb4-{task}\">the tables</a> have every row.", svg, (legend(climb, having), ""))]
    sides = tuple(side for side in having if t["tokens_read"][side])
    missing = [NAME[side] for side in having if side not in sides]
    if sides:
        svg, _ = climb_chart(climb, "tokens_m", "tokens the agent had spent, millions (input, cached input and output together)", lambda v: f"{v:g}", sides=sides)
        absent = f" <b>The token counts of the {missing[0]} agent have not been read for this update, so its curve is not on this chart.</b>" if missing else ""
        out.append(figure(f"run4/{task}_by_tokens", f"The fourth climb, {t['name']}: throughput against the agent's tokens",
                          "The same measurements against all the tokens the agent's model had processed when the measurement was taken (x)." + absent,
                          svg, (legend(climb, sides), "")))
    else:
        out.append(para(f"<i>The chart of {esc(t['name'])} against tokens is not drawn in this update: the agents' token counts have not been read yet. "
                        "The chart against minutes has every measurement.</i>"))
    return out


def task_tables(t):
    """A charted task of the fourth climb, under the fourth climb's heading: one table per side, and before them
    what the probes that were not announced are."""
    out = [f'<h3 id="climb4-{t["task"]}">{esc(t["name"])}: every official measurement</h3>']
    un = t["unannounced"]
    if un:
        n = len(un["probes"])
        names = (": " + "; ".join(esc(name) for name in un["probes"])) if n else ""
        out.append(para(f"<b>Probes that were not announced.</b> After the deadline, {n if n else 'further'} probe{'s' if n != 1 else ''} that the agents were not told about "
                        f"{'were' if n != 1 else 'was'} run on every recorded state{names}. They inform and do not strike: whether a state counts is decided by the "
                        "announced checks alone, and what these probes found is given for each state in the tables." + (f" {esc(un['note'])}" if un["note"] else "")))
    out += [side_table(t, side) for side in NAME if t["points"][side]]
    return "".join(out)


def top_figures():
    """What stands directly under the title and its two lines: the fourth climb's charts, task by task (minutes,
    then tokens); while the fourth climb has no curve, the third climb's two charts."""
    out = []
    for t in FOURTH:
        if t["charted"]:
            out += task_figures(t)
    return "".join(out or third_figures())


def lead():
    """The two lines under the title: what the charts under them are, and where each task is."""
    states = "; ".join(f"{t['task']} {short_state(t)}" for t in FOURTH)
    dry = "<b>A dry run on invented data: the fourth climb's measurements on this page are made up. Not for publication.</b> " if DRY else ""
    what = "The fourth hill climb: an AI coding agent tunes <code>torch.compile</code> and <code>torch.vm</code>, three hours each."
    if ANY4:
        return f"{dry}{what} Now: {esc(states)}. Updated {esc(UPDATED)}."
    return f"{dry}{what} Now: {esc(states)}. Until it has curves, the charts are the third climb's ({DAY3})."


def fourth_section():
    out = ['<h2 id="climb4">The fourth climb</h2>']
    for t in FOURTH:
        out.append(f'<p class="state"><b>{esc(t["name"])}</b> ({esc(t["unit"])}): <b>{esc(task_state(t))}</b>.{headline(t)}</p>')
    if ANY4:
        out.append(para("Its charts are at the top of this page; the rows they are drawn from follow."))
    else:
        out.append(para(f"The charts of the fourth climb are drawn from its first measurement after the start. Until then the charts at the top of this page are those of the "
                        f"latest climb with curves, the third ({DAY3}); its result and what was checked are under <a href=\"#climb\">the third climb</a>."))
    out += [task_tables(t) for t in FOURTH if t["charted"]]
    files = [link("code/run4/RULES.md", "the rules")] + [link(f"code/run4/{t['task']}/TASK.md", f"the task <code>{t['task']}</code>") for t in FOURTH if t["exists"]]
    briefs = sorted(p for p in PUBLISHED if p.startswith("code/run4/prompt_"))
    files += [f'the briefs ({", ".join(link(p, esc(os.path.basename(p))) for p in briefs)})'] if briefs else []
    out.append(para(
        "<b>What this climb is.</b> Per task, two instances of the same AI coding agent work at the same time on the same machine, one on <code>torch.compile</code> and "
        "one on <code>torch.vm</code>, with the same written rules and three hours each; the curve of throughput against what the agent had spent is the result. "
        "<b>New in the fourth climb:</b> an agent may rewrite the model's code, as reusable pieces of PyTorch that another model with the same kind of layer could use "
        "as they are; kernels the agent writes itself are allowed and expected; an agent may declare what belongs in one graph or one region, as a promise that the "
        "checks test; every check that decides whether a state counts is announced beforehand; and both agents were given the same three-point line of attack (make the model's work visible to the "
        "compiler, get the whole computation into one graph, write kernels for the hot subgraphs). A state that fails a check counts for nothing: a side's result is "
        "its best recorded throughput among the states that pass. Probes that were not announced are run on every recorded state after the deadline; they inform and "
        f"do not strike. As the agents got them: {', '.join(files)}. More under <a href=\"#method\">method</a>."))
    push = status.get("push")
    described = f"This update was made at <b>{esc(UPDATED)}</b> and describes {head_text}" + (f" (push {esc(push)})" if push else "") + "."
    out.append(para(
        f"<b>What this page is.</b> <code>torch.vm</code> is an experimental compiler for PyTorch programs that lives in one draft pull request, <a href=\"{PR}\">pytorch/pytorch#205251</a>. "
        "This page is its living progress report, regenerated every six hours. It measures progress with one experiment, the <i>hill climb</i>: an AI coding agent "
        "is given a model, a compiler and a time budget and told to make inference as fast as it can, once with <code>torch.compile</code> and once with "
        "<code>torch.vm</code>; the charts plot the throughput it reached against the tokens and the time it had spent. The latest climb comes first, then the state "
        f"of the pull request, the earlier climbs and how everything was measured. {described} "
        "The page was first published on 2026-11-19 as the write-up of the first climb; that text is kept unchanged <a href=\"first-climb.html\">here</a>."))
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
    if ANY4:
        out += third_figures()
    else:
        out.append(para(f'The third climb\'s two charts are at <a href="#{FIGURES["hill_by_time"]}">the top of this page</a>, where the latest climb with curves is charted.'))
    return "".join(out)


def third_figures():
    """The third climb's two charts: in its section, or at the top of the page while the fourth climb has no curve."""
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
    for t in FOURTH:
        if not any(t["first"].values()):
            continue
        fourth = []
        for side in ("tc", "vm"):
            pts = [p for p in t["points"][side] if p["qps"]]
            top = max((p["qps"] for p in pts if p["state"] in ("pass", "fail", "recorded")), default=None) if t["charted"] else None
            later = (fq(t["best"][side]) if t["best"][side] else "no state") if t["done"] and t["checked"] else "checked after the deadline"
            fourth.append(f"<span>{fq(t['first'][side]) if t['first'][side] else 'not measured'} → <b>{fq(top) if top else 'not yet'}</b></span><br><span class=\"dim\">passing every check, which is what counts: {later}</span>")
        other = "" if t["unit"] == "images/s" else f" ({esc(t['unit'])}: another task, not comparable with the rows above)"
        rows.append([f'<a href="#climb4">Fourth climb</a>: {esc(t["name"])}{other}', time.strftime("%Y-%m-%d", time.gmtime(t["start"])) if t["start"] else "not started",
                     f"the pull request's engine of that day: its Rust engine and its Python layer, both of which the agent may change; {task_state(t)}", f"{t['budget'] / 60:g} h", *fourth])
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
                   + " In the fourth climb every check that decides is announced, and a state that fails one counts for nothing; probes that were not announced are reported next to it."))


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


def pr_section():
    out = ['<h2 id="pr">The pull request</h2>']
    push = status.get("push")
    out.append(para(f'<a href="{PR}">pytorch/pytorch#205251</a>, a draft. This update describes {head_text}' + (f" (push {esc(push)})" if push else "") + "."))
    known_keys = False
    tests = status.get("tests")
    if isinstance(tests, dict) and tests:
        known_keys = True
        out.append("<h3>Tests</h3>" + table(["test file", "result"], [[f"<code>{esc(k)}</code>", f"<span>{esc(v)}</span>"] for k, v in tests.items()], num_from=9))
    if status.get("suite"):
        known_keys = True
        out.append(para(esc(status["suite"])))
    for key, title in (("changes", "Published since the last update"), ("known", "Known to be wrong"), ("next", "Next")):
        value = status.get(key)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and value:
            known_keys = True
            out.append(f"<h3>{title}</h3>" + items(value))
    if not known_keys:
        out.append(para("No status was recorded for this update."))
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
    tasks = "".join(f"<li><b>The task <code>{t['task']}</code>.</b> What is measured: {measured(t['task'])} " + link(f"code/run4/{t['task']}/TASK.md", "The task's file") +
                    " lists its probes and its checks.</li>" for t in FOURTH if measured(t["task"]))
    tasks += "".join(f"<li><b>The task <code>{t['task']}</code></b> (measured in {esc(t['unit'])}) is named by the rules and is not prepared yet; this page shows it once it is.</li>"
                     for t in FOURTH if not measured(t["task"]))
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
    return ('<h2 id="method">Method and caveats</h2>' + fourth + third
            + para('The full write-ups of the earlier climbs: <a href="first-climb.html">the first climb</a> (2026-11-19), '
                   '<a href="../two-compilers-six-hours/">its continuation to six hours</a> (2026-11-20) and <a href="../two-compilers-rust-engine/">the second climb</a> '
                   f'(2026-11-21). Everything this page is made from is in <a href="{GH}/code/run4">code/run4</a>, <a href="{GH}/code/run3">code/run3</a> and '
                   f'<a href="{GH}/results">results</a>.'))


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
SKIPPED = []  # what was to be copied and was not, with the reason


def scrubbed(text, scrub, root=None):
    """TEXT with the machine's places replaced by what the page calls them (SCRUB: pairs of place and name), without
    the place of the agents' own records and, for a result file, without the place of the experiment (ROOT)."""
    for place, label in scrub:
        if place:
            text = text.replace(place, label)
    if root:
        text = text.replace(root, "<the experiment>")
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


# The fourth climb's code and results as they are published: (what, where under site/). Only what is listed here is
# ever copied from the fourth climb's directory: no tree, cache, build, prior work, scratch, output log or binary.
PUBLISH4 = [(f"{H}/{name}", f"code/run4/{name}") for name in ("RULES.md", "measure", "measure.py", "run", "check", "check.py")]
PUBLISH4 += [(path, f"code/run4/{os.path.basename(path)}") for path in sorted(glob.glob(f"{H}/prompt_*.txt"))]
PUBLISH4 += [(f"{HERE}/{name}", f"code/run4/report/{name}") for name in ("make.py", "charts.py", "shot.js", "shot_fig.js", "shot_full.js")]
for task in UNIT:
    PUBLISH4 += [(f"{H}/{task}/{name}", f"code/run4/{task}/{name}") for name in ("TASK.md", "bench.py")]
    for side in NAME:
        PUBLISH4.append((f"{H}/{task}/{side}/README.md", f"code/run4/{task}/README_{side}.md"))
        PUBLISH4 += [(f"{H}/{task}/{side}/{name}", f"results/run4/{task}/{side}/{name}") for name in ("log.jsonl", "config.py", "start_config.py", "journal.md")]
PUBLISH4 = [(src, rel) for src, rel in PUBLISH4 if os.path.isfile(src) and not os.path.islink(src) and os.path.getsize(src) < 3 << 20]
PUBLISHED = {rel for _, rel in PUBLISH4}

LEAD, TOP = lead(), top_figures()  # nothing but the title and these two lines stands above the first chart
body = fourth_section() + pr_section() + third_section() + climbs_section() + before_section() + method_section() + first_section()
TITLE = "One model, two compilers: the hill climb, updated every six hours"
SUB = ("A living progress report on torch.vm, an experimental compiler for PyTorch programs: how fast an AI coding agent makes one model under torch.compile and under "
       f"torch.vm, as throughput against the tokens and time it spent, then the state of the pull request. Updated {UPDATED}.")  # the page's description, as before
NAV = [("#climb4", "the fourth climb"), ("#pr", "the pull request"), ("#climb", "the third climb"), ("#climbs", "every climb so far"), ("#method", "method"), ("#first", "the first climb")]
nav = '<p class="nav">On this page: ' + " · ".join(f'<a href="{href}">{text}</a>' for href, text in NAV) + "</p>"
EXTRA = """
svg text.gut { paint-order:stroke; stroke:var(--surface); stroke-width:4px; stroke-linejoin:round; }
blockquote.note { margin:1em 0; }
td .dim { color:var(--ink2); font-size:.92em; }
p.nav { font-size:.9em; color:var(--ink2); margin:1.6em 0 0; }
p.state { margin:.4em 0; }
p.sub code { font-size:.88em; }
h4.side { display:flex; align-items:center; gap:8px; margin:1.4em 0 0; font-size:.95em; }
table.small { font-size:.85em; margin-top:.3em; table-layout:fixed; min-width:680px; }
table.small td { overflow-wrap:anywhere; }
table.small td.num { white-space:nowrap; }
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
{TOP}
{nav}
{body}
<footer>Source of this page, its code and its results: <a href="https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model">github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model</a>.</footer>
<script>{C.JS}</script>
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
# The fourth climb's code and results: the list above and the harness's tools, every file through the scrub.
for src, rel in PUBLISH4:
    copy_scrubbed(src, f"{SITE}/{rel}", SCRUB4)
if os.path.isdir(f"{H}/tools"):
    copy_tree(f"{H}/tools", f"{SITE}/code/run4/tools", scripts_only=True, scrub=SCRUB4)
for t in FOURTH:
    there = f"{SITE}/results/run4/{t['task']}"
    if t["spent"] and any(t["points"][side] for side in NAME):
        os.makedirs(there, exist_ok=True)
        with open(f"{there}/tokens.json", "w") as f:  # the notes in it are the agents' own words: through the scrub
            f.write(scrubbed(json.dumps(t["spent"], indent=1), SCRUB4, H))
    if t["unannounced"]:  # what the probes that were not announced found
        os.makedirs(there, exist_ok=True)
        with open(f"{there}/unannounced.json", "w") as f:
            f.write(scrubbed(json.dumps(t["unannounced"]["raw"], indent=1), SCRUB4, H))
    if t["verdicts"]:  # what the checks found and each check's output, as for the third climb
        os.makedirs(there, exist_ok=True)
        with open(f"{there}/verdicts.json", "w") as f:
            f.write(scrubbed(json.dumps(t["verdicts"], indent=1), SCRUB4, H))
        outputs = {os.path.basename(path): load(path) for path in sorted(glob.glob(f"{H}/{t['task']}/acc/out/*.json")) if os.path.basename(path) not in ("verdicts.json", "unannounced.json")}
        text = scrubbed(json.dumps(outputs, separators=(",", ":")), SCRUB4, H)
        if len(text) > 2500000:  # without the per-step parts of the training losses, which are most of it
            for value in outputs.values():
                if isinstance(value, dict):
                    value.pop("giou_obj_cls_total", None)
            text = scrubbed(json.dumps(outputs, separators=(",", ":")), SCRUB4, H)
        if outputs and len(text) <= 2900000:
            with open(f"{there}/checks.json", "w") as f:  # every check's output in ONE file, by the name of the file the check wrote
                f.write(text)
        elif outputs:
            SKIPPED.append((f"results/run4/{t['task']}/checks.json", f"{len(text) >> 10} KB: too big to publish in one file, not written"))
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
            subprocess.run(["node", f"{HERE}/shot_fig.js", f"file://{SITE}/index.html", f"{SITE}/results/{name}.png", str(order.index(fid))], check=True, capture_output=True, timeout=120)
        except Exception as e:
            print(f"make: {name}.png not made ({type(e).__name__})")

# What must not be on a public page: checked over everything this update wrote (the first climb's files were public
# already). Each pattern is written in two halves so that this file, which is published, does not contain it.
BANNED = re.compile("|".join(a + b for a, b in (("core-", "v2"), ("are", "as/"), ("int_", "wt"), ("(?<![A-Za-z0-9_])hf_", "[A-Za-z0-9]{30,}"), ("coordi", "nator"), ("buil", "der"), ("kee", "per"),
                                                (r"\.hf_", "token"), (r"hill\d+_", "[a-z]"), (r"\.clau", "de/"), ("ghp_", "[A-Za-z0-9]{20}"), ("gho_", "[A-Za-z0-9]{20}"),
                                                ("github_", "pat_"))), re.I)
PLACES = [value for value in list(LOCAL4.values()) + list(LOCAL3.values()) if len(value) >= 6]  # what local.env names must be nowhere
bad = [(rel, why) for rel, why in SKIPPED]
if DRY:
    bad.append(("index.html", "invented data: a dry run on another root"))
if not HAVE3:
    bad.append(("index.html", "the third climb's measurements were not found"))
for d, subdirs, files in os.walk(SITE):
    for name in subdirs:
        rel = os.path.relpath(os.path.join(d, name), SITE)
        if rel.startswith(("code/run4", "results/run4")) and (name in ("tree", "cache", "prior", "work", "out", "boot", "tests", "__pycache__", "cargo-home", "build") or name.startswith("target")):
            bad.append((rel, "a directory that is no part of the published code"))
    for name in files:
        path = os.path.join(d, name)
        rel = os.path.relpath(path, SITE)
        mine = rel == "index.html" or rel.startswith(("code/run3/", "code/run4/", "results/today/", "results/run3", "results/run4", "results/earlier/", "results/status.json", "results/hill_"))
        if not mine or name.endswith(".png"):
            continue
        if rel.startswith(("code/run4", "results/run4")) and name.endswith((".log", ".so", ".a", ".o", ".pyc", ".rlib", ".pt", ".weights", ".bin")):
            bad.append((rel, "a log or a binary"))
        text = open(path, errors="replace").read()
        if rel == "index.html":
            text = re.sub(r"<blockquote class=\"note\">.*?</blockquote>", "", text, flags=re.S)
            if re.search(r"/home/|/tmp/", text):
                bad.append((rel, "a local path"))
        for m in BANNED.finditer(text):
            bad.append((rel, m.group(0)))
        if any(place in text for place in PLACES):
            bad.append((rel, "a place that local.env names"))
# And what is far too much for the code and results of one update: something was copied that is not a script or a result.
count = size = 0
for sub in ("code/run3", "code/run4", "results/run3", "results/run4", "results/today"):
    for d, _, files in os.walk(f"{SITE}/{sub}"):
        count += len(files)
        size += sum(os.path.getsize(os.path.join(d, name)) for name in files)
if count > 1500 or size > 60 << 20:
    bad.append(("code/run3, code/run4 and results", f"{count} files, {size >> 20} MB"))
for rel, what in sorted(set(bad)):
    print(f"make: NOT FOR PUBLICATION: {rel} contains {what!r}")
print(f"wrote {SITE}/index.html ({len(page):,} bytes); fourth climb: " + "; ".join(f"{t['task']}: {task_state(t)}" for t in FOURTH)
      + f"; charts first: {'the fourth climb' if ANY4 else 'the third climb'}; third climb: {climb_state()}; status keys: {sorted(status)}"
      + (f"; NOT FOR PUBLICATION: {len(set(bad))} findings, see the lines above" if bad else ""))
