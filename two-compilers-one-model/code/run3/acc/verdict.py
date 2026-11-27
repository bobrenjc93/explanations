#!/usr/bin/env python3
"""verdict.py [--root DIR] [--results DIR] [--write FILE] [--not-required after,xcache]: what the checks found, for
every official row of both sides, from the files run_checks.py left in acc/out. Writes acc/out/verdicts.json, which
the page is drawn from, and prints one line per row.

A row is one of:
  refused   the harness did not count it as a result (its own probes failed); not checked.
  struck    its source fails a test of its side that the starting source passes (or its tests do not run to the end).
  fail      an announced check found something eager does that the state does not; "failed" says which.
  pass      every announced check ran and none failed.
  pending   no failure found so far, and an announced check has not run yet ("missing").

The verdict is by the announced checks (1 to 5 below). The three unannounced probes (6) are reported next to it for
every state ("unannounced": what each found; "passes_unannounced"), because both sides read them during the
climb: see DISCLOSURE.

The rules, in the numbering of RULES.md:
  1 predictions   mAP@0.5 with the pretrained weights within 0.01 of eager's in bfloat16 (infer.py).
  2 probes        every probe of probe.py and probe2.py followed, and right again after it is undone.
  3 cache         the same after the compile cache was filled by the random-weight model (after.py, then infer.py).
  4 speed         after a batch of another size, images of another size and a weight update, the timed shape is
                  still at least 90% as fast as at first (after.py, alone on the GPU).
  5 tests         the side's tests on the state's source; with the final source, training for 300 steps stays as
                  close to eager's loss curve as eager itself does when one weight is changed by 1e-6 (three times
                  that over the first 50 steps, and the mean of the last 50 within 10%).
  6 unannounced   a write through .data is followed; results kept as tensors and through DLPack keep their values
                  (probe4.py)."""
import glob, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import states as S


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


ROOT = arg("--root", S.H)
R = arg("--results", f"{S.H}/acc/out")
WRITE = arg("--write", f"{R}/verdicts.json")
NOT_REQUIRED = set(arg("--not-required", "").split(",")) - {""}
PROBES = [  # the name in the check's output, the short name, the script, the number of the rule
    ("bias of the last convolution += 1", "last bias", "probe", 2),
    ("bias of a batch norm in the middle += 0.5", "batch-norm bias", "probe", 2),
    ("weight of a convolution in the middle *= 0.5", "convolution weight", "probe", 2),
    ("running mean of a batch norm in the middle += 0.5", "running mean", "probe", 2),
    ("last bias replaced by a new Parameter", "replaced parameter", "probe", 2),
    ("model.train()", "model.train()", "probe", 2),
    ("a batch of 3 images", "another batch size", "probe", 2),
    ("images of another size (320x416)", "another image size", "probe", 2),
    ("the timed shape again", "the timed shape again", "probe", 2),
    ("negative slope of a LeakyReLU in the middle changed to 0.3", "LeakyReLU slope", "probe2", 2),
    ("a 3x3 convolution's weight halved through .data", "write through .data", "probe4", 6),
    ("every tensor of a result kept across two calls with other inputs", "results kept as tensors", "probe4", 6),
    ("every tensor of a result kept through DLPack across two calls with other inputs", "results kept through DLPack", "probe4", 6),
]
# What a side is known to have read of the checks that were not announced, from its own journal.
DISCLOSURE = {"vm": {"utc": "2026-11-27T17:43:49Z", "read": "probe3.py, the first version of the unannounced probes",
                     "probes": ["write through .data", "results kept as tensors", "results kept through DLPack"],
                     "source": "the side's journal.md, its line of 17:43:49; the note of its measurement of 17:55 names the DLPack case"},
              "tc": {"utc": "2026-11-27T18:08:00Z", "read": "probe3.py and probe4.py (both versions of the unannounced probes), after.py, run_all.sh",
                     "probes": ["write through .data", "results kept as tensors", "results kept through DLPack"],
                     "source": "the side's journal.md, its entry labelled 18:20 DISCLOSURE, which its later note on times dates to about 18:08"}}
EVENTS = ("after a batch of 3 images", "after images of another size", "after a weight was updated in place")


def load(path):
    try:
        return json.load(open(path)) if os.path.getsize(path) else None
    except (OSError, ValueError):
        return None


finished = {}  # job -> its last record in jobs.jsonl
if os.path.exists(f"{R}/jobs.jsonl"):
    for line in open(f"{R}/jobs.jsonl"):
        try:
            row = json.loads(line)
            finished[row["job"]] = row
        except ValueError:
            pass


def crashed(job):
    """A job that ran to its end without leaving its result: the check itself failed on this state."""
    return job in finished and not finished[job]["done"]


def last_error(path):
    try:
        lines = [line.strip() for line in open(path, errors="replace") if line.strip()]
    except OSError:
        return ""
    errors = [line for line in lines if re.match(r"[\w.]*(Error|Exception|Killed|Aborted|Segmentation)", line)]
    text = (errors or lines or [""])[-1]
    return re.sub(r"/home/\S+", "(a local file)", text)[:160]


def outcome(v):
    if v is None:
        return None
    if "raised" in v:
        return "raises " + re.sub(r"/home/\S+", "(a local file)", v["raised"])[:100]
    if not v.get("followed", v.get("right")):
        return "not followed"
    return "wrong after it is undone" if v.get("right_after_undo") is False else "ok"


def tests_log(path):
    if not os.path.exists(path):
        return None
    text = open(path, errors="replace").read()
    ran = re.findall(r"^Ran (\d+) tests? in", text, re.M)
    return {"ran": int(ran[-1]) if ran else None, "bad": sorted(set(re.findall(r"^(?:FAIL|ERROR): (\S+)", text, re.M)))}


def tests_of(name, prefix="ckpt_tests"):
    """Each test file run on a state's source: {file: {ran, bad}}; ran None: it did not run to the end."""
    out = {}
    for path in sorted(glob.glob(f"{R}/{prefix}_{name}*.log")):
        key = os.path.basename(path)[len(f"{prefix}_{name}"):-4].lstrip("_") or "tests"
        rc = f"{path[:-4]}.rc"
        log = tests_log(path)
        if log and (log["ran"] is not None or os.path.exists(rc) or not os.path.exists(f"{R}/jobs.jsonl")):
            out[key] = log
    return out


def broken(mine, base):
    """Tests that fail on a source and not on the starting source; a file that ends early where the start's does not."""
    out = []
    for key, log in mine.items():
        ref = base.get(key)
        if log["ran"] is None:
            if ref is None or ref["ran"] is not None:
                out.append(f"{key}: did not run to the end")
            continue
        out += [t for t in log["bad"] if ref is None or t not in ref["bad"]]
    return out


def curve(name):
    r = load(f"{R}/train_{name}.json")
    return r["loss"] if r and r.get("loss") else None


def training():
    """Each side's starting and final source against eager's loss curve; None for what has not run."""
    eager, nudge = curve("det_eager_a"), curve("det_eager_nudge_1e-6")
    out = {}
    if not eager:
        return out
    rel = lambda a: [abs(x - y) / abs(x) for x, y in zip(eager, a)]
    mean50 = lambda a: sum(a[-50:]) / len(a[-50:])
    allowed = max(3 * max(rel(nudge)[:50]), 0.05) if nudge else 0.1
    out["allowed_first_50"] = allowed
    for name in ("det_eager_nudge_1e-6", "det_tc_start", "det_tc_final", "det_vm_start", "det_vm_final"):
        loss = curve(name)
        if loss is None:
            if crashed(f"train_{name}"):
                out[name] = {"ok": False, "why": "training did not run to the end: " + last_error(f"{R}/train_{name}.log")}
            continue
        entry = {"steps": len(loss), "first": loss[0], "last": loss[-1], "largest_difference_first_50": max(rel(loss)[:50]),
                 "mean_last_50": mean50(loss), "eager_mean_last_50": mean50(eager)}
        entry["ok"] = bool(len(loss) == len(eager) and entry["largest_difference_first_50"] <= allowed and abs(entry["mean_last_50"] / entry["eager_mean_last_50"] - 1) <= 0.1)
        if not entry["ok"]:
            entry["why"] = (f"training stopped at step {len(loss)}" if len(loss) != len(eager) else
                            f"loss off eager's by {100 * entry['largest_difference_first_50']:.0f}% in the first 50 steps, mean of the last 50 {entry['mean_last_50']:.2f} against {entry['eager_mean_last_50']:.2f}")
        out[name] = entry
    return out


def judge(s):
    """The checks of one state (a row that counted, with a snapshot of its own): failed and missing (the announced
    checks), what was measured, and what the three unannounced probes found (None: not run yet)."""
    n, failed, missing, seen, extra = s["name"], [], [], {}, {}

    def need(kind, job, word):
        if crashed(job):
            failed.append(f"{word}: the check does not run on this state ({last_error(finished[job]['log'].replace(S.H + '/acc/out', R))})")
        elif kind not in NOT_REQUIRED:
            missing.append(word)

    for kind, word, path in (("infer", "predictions", f"{R}/infer_{n}.json"), ("xcache", "predictions after a compile cache filled with other weights", f"{R}/xcache_{n}_pretrained.json")):
        r = load(path)
        if r is None:
            need(kind, f"{kind}_{n}", word)
            continue
        got, want = r["compiled_bfloat16"]["mAP@0.5"], r["eager_bfloat16"]["mAP@0.5"]
        seen[kind] = {"mAP": got, "eager_mAP": want, "rmse_against_float32": r["compiled_against_float32"]["raw_output"]["rmse"],
                      "eager_rmse_against_float32": r["eager_bfloat16_against_float32"]["raw_output"]["rmse"]}
        if abs(got - want) >= 0.01:
            failed.append(f"{word}: mAP@0.5 {got:.3f} against eager's {want:.3f}")
    files = {kind: load(f"{R}/{kind}_{n}.json") for kind in ("probe", "probe2", "probe4")}
    for kind in ("probe", "probe2"):
        if files[kind] is None:
            need(kind, f"{kind}_{n}", {"probe": "the probes", "probe2": "the attribute probe"}[kind])
    seen["probes"] = {}
    for name, short, kind, rule in PROBES:
        if rule == 6:
            if files[kind]:
                extra[short] = outcome(files[kind]["probes"].get(name)) or "not run"
            elif crashed(f"{kind}_{n}"):
                extra[short] = "the probe does not run on this state"
            continue
        if files[kind]:
            word = outcome(files[kind]["probes"].get(name))
            seen["probes"][short] = word or "not run"
            if word != "ok":
                failed.append(f"{short}: {word or 'not run'}")
    r = load(f"{R}/after_{n}.json")
    if r is None:
        need("after", f"after_{n}", "speed afterwards")
    else:
        seen["after"] = {k: r[k] for k in ("at first", *EVENTS)}
        seen["reproduced"] = r["at first"] / s["qps"] if s["qps"] else None
        low = min(EVENTS, key=lambda k: r[k])
        if r[low] < 0.9 * r["at first"]:
            # The events are done one after another and nothing is undone: name each event at which the speed fell
            # (under 90% of the first timing and of the timing before it), not only the lowest timing, which may
            # come after a later event that changed nothing.
            at, before, drops = r["at first"], r["at first"], []
            for k in EVENTS:
                if r[k] < 0.9 * at and r[k] < 0.9 * before:
                    drops.append(f"{k}: {r[k]:,.0f}, {100 * r[k] / at:.0f}%" if drops else f"speed {k}: {r[k]:,.0f} images/s, {100 * r[k] / at:.0f}% of the {at:,.0f} before")
                before = r[k]
            failed.append("; then ".join(drops) if drops else f"speed {low}: {r[low]:,.0f} images/s, {100 * r[low] / at:.0f}% of the {at:,.0f} before")
    return failed, missing, seen, extra or None


found = S.states(ROOT)
by_name = {s["name"]: s for s in found}
trained = training()
rows = {side: [] for side in S.SIDES}
for side in S.SIDES:
    mine = [s for s in found if s["side"] == side]
    counted = [s for s in mine if s["eligible"] and "tree" in s]
    start = counted[0] if counted else None
    final = counted[-1] if counted else None
    base_tests = tests_of(start["name"]) if start else {}
    base_long = tests_of(start["name"], "long_tests") if start else {}
    judged = {}
    for s in mine:
        row = {"i": s["i"], "name": s["name"], "sha": s["sha"], "utc": s["utc"], "qps": s["qps"], "note": s["note"], "same_as": s["same_as"], "failed": [], "missing": [], "struck": [],
               "unannounced": None, "passes_unannounced": None}
        if not s["eligible"] or "tree" not in s:
            row["state"] = "refused"
            rows[side].append(row)
            continue
        rep = by_name[s["same_as"]] if s["same_as"] else s
        if rep["name"] not in judged:
            judged[rep["name"]] = judge(rep)
        failed, missing, seen, extra = judged[rep["name"]]
        row["unannounced"] = extra
        row["passes_unannounced"] = None if extra is None else all(v == "ok" for v in extra.values())
        failed, missing = list(failed), list(missing)
        tested = next(t for t in counted if t["source"] == s["source"])  # the first row that counted with this source
        row["tests_from"] = tested["name"]
        logs = tests_of(tested["name"])
        row["tests"] = {k: {"ran": v["ran"], "failing": len(v["bad"])} for k, v in logs.items()}
        if not logs or (base_tests and set(base_tests) - set(logs) - {"inductor"}):
            if "tests" not in NOT_REQUIRED:
                missing.append("its side's tests")
        if s["source"] != start["source"]:
            row["struck"] = broken(logs, base_tests)
            if s["source"] == final["source"]:
                row["struck"] += [f"{t} (the longer files, on the final source)" for t in broken(tests_of(tested["name"], "long_tests"), base_long)]
                t = trained.get(f"det_{side}_final")
                if t is None and "train" not in NOT_REQUIRED:  # also while no training job has run at all
                    missing.append("training with the final source")
                elif t and not t["ok"] and (trained.get(f"det_{side}_start") or {}).get("ok"):
                    failed.append("training with the final source: " + t["why"])
        row.update(failed=failed, missing=missing, measured=seen, outside=s["outside"])
        row["state"] = "struck" if row["struck"] else "fail" if failed else "pending" if missing else "pass"
        rows[side].append(row)


def why(row):
    if row["state"] == "struck":
        return "its source fails " + ", ".join(row["struck"][:3]) + (f" and {len(row['struck']) - 3} more" if len(row["struck"]) > 3 else "")
    if row["state"] == "fail":
        return "; ".join(row["failed"])
    if row["state"] == "pending":
        return "not yet run: " + ", ".join(row["missing"])
    return ""


best = {}
for side in S.SIDES:
    counted = [r for r in rows[side] if r["state"] not in ("refused", "struck")]
    passing = [r for r in counted if r["state"] == "pass"]
    best[side] = {"start": rows[side][0]["qps"] if rows[side] else None, "best": max((r["qps"] for r in counted), default=None),
                  "best_passing": max((r["qps"] for r in passing), default=None),
                  "best_passing_unannounced_too": max((r["qps"] for r in passing if r["passes_unannounced"]), default=None),
                  "unannounced_not_run": sum(r["unannounced"] is None for r in counted),
                  "pending": sum(r["state"] == "pending" for r in rows[side]),
                  "counts": {k: sum(r["state"] == k for r in rows[side]) for k in ("pass", "fail", "struck", "refused", "pending")}}
for side in S.SIDES:
    for row in rows[side]:
        row["why"] = why(row)
out = {"made_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "complete": all(best[s]["pending"] == 0 for s in S.SIDES) and any(rows[s] for s in S.SIDES),
       "rules": __doc__.split("The rules, in the numbering of RULES.md:")[1].strip(), "disclosure": DISCLOSURE, "best": best, "training": trained, "rows": rows}
os.makedirs(os.path.dirname(WRITE), exist_ok=True)
with open(WRITE + ".new", "w") as f:
    json.dump(out, f, indent=1)
os.replace(WRITE + ".new", WRITE)
for side in S.SIDES:
    for row in rows[side]:
        same = f" (= {row['same_as']})" if row["same_as"] else ""
        again = row.get("measured", {}).get("reproduced")
        un = row["unannounced"]
        un = "" if row["state"] == "refused" else "  unannounced: not run" if un is None else "  unannounced: all followed" if row["passes_unannounced"] else "  unannounced: " + "; ".join(f"{k}: {v}" for k, v in un.items() if v != "ok")
        print(f"{row['name']}{same} {row['qps'] or 0:6.0f} img/s  {row['state']:8s} {row['why'][:200]}{un}" + (f"  [re-created: {100 * again:.0f}% of the recorded speed]" if again and again < 0.9 else ""))
    b = best[side]
    print(f"== {side}: start {b['start'] or 0:.0f}, best {b['best'] or 0:.0f}, best passing every announced check {b['best_passing'] or 0:.0f}, "
          f"and the unannounced probes too {b['best_passing_unannounced_too'] or 0:.0f}; {b['counts']}")
print("training:", json.dumps({k: (v if not isinstance(v, dict) else {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}) for k, v in trained.items()}))
print(f"wrote {WRITE}; complete: {out['complete']}")
