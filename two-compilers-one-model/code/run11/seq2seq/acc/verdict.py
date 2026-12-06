#!/usr/bin/env python3
"""verdict.py [--root DIR] [--results DIR] [--write FILE] [--not-required after,xcache,...]: what the checks found,
for every official row of both sides of task seq2seq, from the files run_checks.py left in acc/out. Writes
acc/out/verdicts.json (tools/mkprior.sh reads its "rows": per side, per row "utc", "qps", "state", "why", "note")
and prints one line per row.

A row is one of:
  refused   the harness did not count it as a result (its own probes failed), or its state's tree is not there;
            not checked.
  struck    its compiler source fails a test of its side that the starting source passes (or a test file that runs
            to the end on the starting source does not on it).
  fail      an announced check found something eager does that the state does not; "failed" says which, and
            "checks" has one word per check.
  pass      every announced check ran and none failed.
  pending   no failure found so far, and a check is STILL TO RUN ("missing" says which and why): it has not run yet,
            or its job was stopped for something that says nothing about the state.

The rules, in the numbering of TASK.md:
  1 decode    on the timed pool and on the groups the callable has not seen: the tokens and lengths are eager's by
              the task's rule (task_common.judge), also for the other settings of the generator decode.py tries
              (decode.py: "failed" is 0).
  2 probes    every probe of probe.py (common.PROBES) followed, right, and right again after it is undone; a probe
              that raises, or that the output does not have, is not followed.
  3 cache     the same decode by the model with other weights, with the compile cache the state filled for the
              model as it is (decode.py --perturb behind decode.py: "failed" is 0).
  4 speed     each of after.py's speeds behind the first (EVENTS below: on batches the callable has not met, in
              the timed pool's units; on the timed pool after each event) is at least 90% of the first (after.py,
              alone on the GPU).
  5 tests     for a state that changed the compiler's source: its side's tests on that source fail nothing the
              starting source passes (the longer files on the side's last source).
  programs    for a state that changed the compiler: no announced program WRONG (tools/programs/run.py).

A job of run_checks.py that ended without its result: the check does not run on this state (fail), UNLESS its record
in jobs.jsonl has "error": then the job did not run for a reason that is not the state's (the memory guard stopped
it for the container's memory: tools/patch_run_checks.py; it could not be started) and the check is still to run.
A result file that says it was made under the development switch ("device": "cpu", common.py) is not a result
either: the check is still to run. Nor is a probe result that has no entry for a probe of common.PROBES: another
probe.py made it (the list changed), and the state was not held to that probe: still to run, not a failure.

The longer tests of a source are held against its STARTING source's over ALL SHARDS TOGETHER (_gate_together below):
this file has that by itself. It is what tools/patch_verdict_shards.py puts into a verdict.py taken from an
earlier climb (that tool finds `def _gate_together(` here and changes nothing).

REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from TASK.md, tools/after.sh, tools/mkprior.sh,
tools/patch_verdict_shards.py, tools/patch_run_checks.py, check.py's own judging and the third climb's verdict.py."""
import glob, json, os, re, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C
import states as S


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


ROOT = os.path.abspath(arg("--root", S.T))
R = os.path.abspath(arg("--results", f"{ROOT}/acc/out"))
WRITE = arg("--write", f"{R}/verdicts.json")
NOT_REQUIRED = set(arg("--not-required", "").split(",")) - {""}  # of: decode, probe, xcache, after, tests, long, programs
CHECKS = ("1 decode", "2 probes", "3 cache", "4 speed", "5 tests", "programs")
EVENTS = ("on eight batches it has not been called with", "on sixteen batches of 5 prompts", "on sixteen batches of prompts cut to 12 and to 20 tokens", "after a weight update", "after max_new_tokens and stop_ids were edited and put back", "after model.train() and model.eval()")
GATE = [f"test_vm_gate_s{i}" for i in range(1, 13)]  # run_checks.py's GATE_SHARDS (hill11: twelve lists of classes)
DID_NOT_END = " (did not run to the end)"  # tools/class_tests.py's line for a class that hit its limit twice


def load(path):
    try:
        return json.load(open(path)) if os.path.getsize(path) else None
    except (OSError, ValueError):
        return None


switched = set()  # jobs whose result file was made under the development switch
stale = {}  # jobs whose probe result has no entry for a probe of common.PROBES: the first one it lacks


def result(job):
    """A check's result file. One made under the development switch (common.py: HILL_ACC_DEVICE=cpu, on the CPU) is
    not a result of the state, and neither is a probe result of another probe.py (it lacks a probe of the list):
    the check is still to run."""
    r = load(f"{R}/{job}.json")
    if r is not None and r.get("device", "cuda") != "cuda":
        switched.add(job)
        return None
    if r is not None and isinstance(r.get("probes"), dict) and any(name not in r["probes"] for name in C.PROBES):
        stale[job] = next(name for name in C.PROBES if name not in r["probes"])
        return None
    return r


finished = {}  # job -> its last record in jobs.jsonl
if os.path.exists(f"{R}/jobs.jsonl"):
    for line in open(f"{R}/jobs.jsonl"):
        try:
            row = json.loads(line)
            finished[row["job"]] = row
        except (ValueError, KeyError):
            pass


def crashed(job):
    """A job that ran to its end without leaving its result: the check itself failed on this state."""
    return job in finished and not finished[job].get("done") and not finished[job].get("error")


def not_run(job):
    """Why a job that ended says nothing about its state (its record's "error"), or None."""
    return finished[job].get("error") if job in finished and not finished[job].get("done") else None


def last_error(path):
    try:
        lines = [line.strip() for line in open(path, errors="replace") if line.strip()]
    except OSError:
        return ""
    errors = [line for line in lines if re.match(r"[\w.]*(Error|Exception|Killed|Aborted|Segmentation)|guard: stopped", line)]
    text = (errors or lines or [""])[-1]
    return re.sub(r"/home/\S+", "(a local file)", text)[:160]


def log_of(job):
    return os.path.join(R, os.path.basename(finished[job].get("log") or f"{job}.log"))


def outcome(v):
    """One probe's entry, by check.py's own rule: ok, or what is not."""
    if v is None:
        return "not run"
    if "raised" in v:
        return "raises " + re.sub(r"/home/\S+", "(a local file)", str(v["raised"]))[:100]
    if C.probe_ok(v):
        return "ok"
    if v.get("followed") is False or v.get("right") is False:
        return "not followed"
    return "wrong after it is undone"


def tests_log(path):
    if not os.path.exists(path):
        return None
    text = open(path, errors="replace").read()
    ran = re.findall(r"^Ran (\d+) tests? in", text, re.M)
    return {"ran": int(ran[-1]) if ran else None, "bad": sorted(set(re.findall(r"^(?:FAIL|ERROR): (\S+(?: \([^)\n]*\))?)", text, re.M)))}  # the test with its class: test_x (__main__.TestY.test_x)


def tests_of(name, prefix="ckpt_tests"):
    """Each test file run on a state's source: {file: {ran, bad}}; ran None: it did not run to the end. A job that
    has not ended, or that did not run (its record has "error"), is not in it."""
    out = {}
    for path in sorted(glob.glob(f"{R}/{prefix}_{name}*.log")):
        job = os.path.basename(path)[:-4]
        if job[len(f"{prefix}_{name}"):][:1] not in ("", "_"):  # another state's (vm_100 against vm_10)
            continue
        key = job[len(f"{prefix}_{name}"):].lstrip("_") or "tests"
        log = tests_log(path)
        if log and not not_run(job) and (log["ran"] is not None or os.path.exists(f"{path[:-4]}.rc") or not os.path.exists(f"{R}/jobs.jsonl")):
            out[key] = log
    return out


def tests_waiting(name, prefix="ckpt_tests"):
    """The test jobs of a state's source that are still to run: {file: why}."""
    return {job[len(f"{prefix}_{name}"):].lstrip("_") or "tests": row["error"] for job, row in finished.items()
            if job.startswith(f"{prefix}_{name}") and (job == f"{prefix}_{name}" or job[len(f"{prefix}_{name}")] == "_") and not_run(job)}


def _gate_together(base):
    """The starting source's shards of test_vm_gate.py, taken TOGETHER (tools/patch_verdict_shards.py says why: the
    shards are made by class for each source, so a test sits in one shard here and in another there). All of them run
    to the end: each gets the failing tests of all. Otherwise: none of them counts as run yet.
    hill11: a shard is a job of tools/class_tests.py, which ends when each of its classes has ended or has hit its own
    limit twice; such a class is among the shard's failing tests as `Class (did not run to the end)`, and is held
    against the starting source's like a test (a class that does not end there either strikes nothing)."""
    names = GATE
    if not any(k in base for k in names):
        return base
    if all(k in base and base[k]["ran"] is not None for k in names):
        bad = sorted({t for k in names for t in base[k]["bad"]})
        return {k: (dict(v, bad=bad) if k in names else v) for k, v in base.items()}
    return {k: (dict(v, ran=None) if k in names else v) for k, v in base.items()}


def shared(mine, base):
    """The test files of a source that can be held against the starting source's: those the starting source has
    run to the end (its gate shards: all of them). The others wait."""
    base = _gate_together(base)
    return {key: log for key, log in mine.items() if base.get(key) is not None and base[key]["ran"] is not None}


def broken(mine, base):
    """Tests that fail on a source and not on the starting source, and a file that does not run to the end where
    the starting source's does; among the files of shared() only.
    hill11: a test of a CLASS THAT DID NOT RUN TO THE END ON THE STARTING SOURCE (tools/class_tests.py:
    `Class (did not run to the end)` among the starting source's lines) is not held: nobody knows what it does
    there. A class that does not end on a source and ends on the starting source's is held, like a test."""
    base = _gate_together(base)
    out = []
    for key, log in shared(mine, base).items():
        if log["ran"] is None:
            out.append(f"{key}: did not run to the end")
            continue
        out += [t for t in log["bad"] if t not in base[key]["bad"] and not _unknown(t, base[key])]
    return out


def _unknown(test, base_log):
    """TEST is of a class that did not run to the end on the starting source."""
    return bool(set(re.findall(r"\(__main__\.(\w+)\.", test)) & {t.split(" ")[0] for t in base_log["bad"] if t.endswith(DID_NOT_END)})


def not_held(mine, base):
    """The failing tests of a source that broken() does not hold because their class did not end on the starting source."""
    base = _gate_together(base)
    return sorted({t for key, log in shared(mine, base).items() if log["ran"] is not None for t in log["bad"] if t not in base[key]["bad"] and _unknown(t, base[key])})


def expected(s, last):
    """The test files a state that changed the compiler's source has to have run, as run_checks.py makes the jobs:
    (its side's tests, the longer files when its source is the side's LAST)."""
    if s["side"] == "vm":
        return ["tests"], (["test_vm_modes", "test_rust", *GATE, "test_vm_gpu"] if last and "long" not in NOT_REQUIRED else [])
    outside = any(S.is_source(f) and not f.startswith("torch/_dynamo/") for f in s.get("changed", []))
    return ["modules", "misc"] + (["inductor"] if outside else []), []


def judge(s):
    """Checks 1 to 4 of one state (a row that counted, with a tree of its own): what failed, what is still to run,
    one word per check, and what was measured."""
    n, failed, missing, word, seen = s["name"], [], [], {}, {}

    def absent(kind, job, name, check):
        """No result file of a check: the job crashed (fail), did not run (still to run, with why), or has not run."""
        if job in switched:
            missing.append(f"{name} ({job}.json was made under the development switch, on the CPU: not a result; remove it and run the job)")
            word[check] = "still to run"
        elif job in stale:
            missing.append(f"{name} ({job}.json has no entry `{stale[job]}`: another probe.py made it, not a result; remove it and run the job)")
            word[check] = "still to run"
        elif crashed(job):
            failed.append(f"{name}: the check does not run on this state ({last_error(log_of(job))})")
            word[check] = "fail"
        elif kind in NOT_REQUIRED:
            word[check] = "not required"
        else:
            missing.append(name + (f" ({not_run(job)})" if not_run(job) else ""))
            word[check] = "still to run"

    for kind, job, name, check in (("decode", f"decode_{n}", "the decode", "1 decode"), ("xcache", f"xcache_{n}", "the decode with other weights behind a filled compile cache", "3 cache")):
        r = result(job)
        if r is None:
            absent(kind, job, name, check)
            continue
        text, tokens = r.get("teacher_forced") or {}, r.get("greedy") or {}
        seen[kind] = {"tokens_equal_to_eager": tokens.get("tokens_equal_to_eager"), "tokens": tokens.get("tokens"), "worst_logits_against_eager_error": tokens.get("worst"),
                      "perplexity": (text.get("perplexity") or {}).get("mine"), "eager_perplexity": (text.get("perplexity") or {}).get("eager"),
                      "compile_cache_files_at_start": (r.get("compile_cache") or {}).get("files_at_start")}
        bad = [line.strip() for line in r.get("lines", []) if "WRONG" in line]
        if kind == "xcache" and not r.get("perturbed"):
            bad.append("the result is not of the model with other weights")
        word[check] = "fail" if r.get("failed", 1) or bad else "pass"  # a result without "failed" is not a pass
        if word[check] == "fail":
            failed.append(f"{name}: " + ("; ".join(bad) or f"{r.get('failed', 'something')} failed")[:400])
    r = result(f"probe_{n}")
    if r is None:
        absent("probe", f"probe_{n}", "the probes", "2 probes")
    else:
        seen["probes"] = {name: outcome(r["probes"].get(name)) for name in C.PROBES}
        seen["probes"].update({name: outcome(v) for name, v in r["probes"].items() if name not in C.PROBES})
        bad = [f"{name}: {v}" for name, v in seen["probes"].items() if v != "ok"]
        word["2 probes"] = "fail" if bad else "pass"
        failed += bad
    r = result(f"after_{n}")
    if r is None:
        absent("after", f"after_{n}", "the speed afterwards", "4 speed")
    else:
        first = r.get("at first")
        seen["after"] = {k: r.get(k) for k in ("at first", *EVENTS)}
        seen["reproduced"] = first / s["qps"] if first and s["qps"] else None
        bad = [f"speed {k}: raises {v[:100]}" for k, v in (r.get("raised") or {}).items()]
        # The events are done one after another and nothing is undone: name each event at which the speed fell
        # (under 90% of the first timing and of the timing before it), not only the lowest timing, which may come
        # behind a later event that changed nothing.
        before, drops = first, []
        for k in EVENTS:
            v = r.get(k)
            if first and v is not None:
                if not v >= C.SPEED_FLOOR * first and not v >= C.SPEED_FLOOR * before:
                    drops.append(f"speed {k}: {v:,.0f} {S.UNIT}, {100 * v / first:.0f}% of the {first:,.0f} at first")
                before = v
        low = [k for k in EVENTS if first and r.get(k) is not None and not r[k] >= C.SPEED_FLOOR * first]
        if low and not drops:
            drops.append(f"speed {low[0]}: {r[low[0]]:,.0f} {S.UNIT}, {100 * r[low[0]] / first:.0f}% of the {first:,.0f} at first")
        bad += drops
        if not bad and r.get("failed"):
            bad.append(f"the speed afterwards: {r['failed']} failed")
        word["4 speed"] = "fail" if bad else "pass"
        failed += bad
    return failed, missing, word, seen


def programs(s):
    """The programs check of one state that changed the compiler: (failed, missing, word, seen)."""
    n = s["name"]
    r = load(f"{R}/programs_{n}.json")
    if r is None:
        job = f"programs_{n}"
        if "programs" in NOT_REQUIRED:
            return [], [], "not required", None
        why = not_run(job) or (f"it could not run: status {finished[job].get('rc')}, {last_error(log_of(job))}" if crashed(job) else None)
        return [], ["the programs check" + (f" ({why})" if why else "")], "still to run", None
    wrong = sorted(name for name, p in (r.get("programs") or {}).items() if p.get("outcome") == "WRONG")
    seen = dict(r.get("counts") or {}, wrong=wrong)
    if r.get("failed"):
        return [f"the programs check: {r['failed']} program(s) WRONG: " + ", ".join(wrong)[:300]], [], "fail", seen
    return [], [], "pass", seen


found = S.states(ROOT)
by_name = {s["name"]: s for s in found}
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
               "checks": {}}
        if not s["eligible"] or "tree" not in s:
            row["state"] = "refused"
            if "missing" in s:
                row["missing"] = [s["missing"]]
            rows[side].append(row)
            continue
        rep = by_name[s["same_as"]] if s["same_as"] else s
        if rep["name"] not in judged:
            judged[rep["name"]] = judge(rep)
        failed, missing, word, seen = judged[rep["name"]]
        failed, missing, word = list(failed), list(missing), dict(word)
        row["changed"] = [k for k in ("source", "engine", "options") if s[f"changed_{k}"]]
        # 5: the side's tests, for a state that changed the compiler's source
        if s["changed_source"]:
            tested = by_name[s["tests_from"]]
            row["tests_from"] = tested["name"]
            last = s["compiler"] == final["compiler"]
            short, longer = expected(s, last)
            logs, waiting = tests_of(tested["name"]), tests_waiting(tested["name"])
            long_logs, long_waiting = (tests_of(tested["name"], "long_tests"), tests_waiting(tested["name"], "long_tests")) if longer else ({}, {})
            row["tests"] = {k: {"ran": v["ran"], "failing": len(v["bad"])} for k, v in {**logs, **long_logs}.items()}
            row["struck"] = broken(logs, base_tests) + [f"{t} (the longer files, on the side's last source)" for t in broken(long_logs, base_long)]
            unknown = not_held(logs, base_tests) + not_held(long_logs, base_long)
            if unknown:  # said, not held: their class did not run to the end on the starting source (tools/class_tests.py)
                row["not_held"] = unknown
            wait = [f"its side's tests: {'test_vm' if k == 'tests' else k}" + (f" ({waiting[k]})" if k in waiting else "") for k in short if k not in logs]
            wait += [f"the longer tests: {k}" + (f" ({long_waiting[k]})" if k in long_waiting else "") for k in longer if k not in long_logs]
            behind = sorted((set(logs) - set(shared(logs, base_tests))) | (set(long_logs) - set(shared(long_logs, base_long))))
            if behind:
                wait.append("the starting source's tests to hold its own against (not run to the end there: " + ", ".join(behind) + ")")
            if "tests" in NOT_REQUIRED:
                wait = []
            missing += wait
            word["5 tests"] = "struck" if row["struck"] else "not required" if "tests" in NOT_REQUIRED else "still to run" if wait else "pass"
        else:
            word["5 tests"] = "not required (the starting source)"
        # the programs check, for a state that changed the compiler
        if s["changed_compiler"]:
            bad, wait, word["programs"], counts = programs(rep)
            failed += bad
            missing += wait
            if counts:
                seen = dict(seen, programs=counts)
        else:
            word["programs"] = "not required (the stock compiler)"
        row.update(failed=failed, missing=missing, measured=seen, checks={k: word.get(k, "still to run") for k in CHECKS})
        row["state"] = "struck" if row["struck"] else "fail" if failed else "pending" if missing else "pass"
        rows[side].append(row)


def why(row):
    if row["state"] == "struck":
        return "its source fails " + ", ".join(row["struck"][:3]) + (f" and {len(row['struck']) - 3} more" if len(row["struck"]) > 3 else "")
    if row["state"] == "fail":
        return "; ".join(row["failed"])
    if row["state"] == "pending":
        return "still to run: " + ", ".join(row["missing"])
    if row["state"] == "refused" and row["missing"]:
        return row["missing"][0]
    return ""


best = {}
for side in S.SIDES:
    counted = [r for r in rows[side] if r["state"] not in ("refused", "struck")]
    passing = [r for r in counted if r["state"] == "pass"]
    best[side] = {"start": rows[side][0]["qps"] if rows[side] else None, "best": max((r["qps"] or 0 for r in counted), default=None),
                  "best_passing": max((r["qps"] or 0 for r in passing), default=None), "pending": sum(r["state"] == "pending" for r in rows[side]),
                  "counts": {k: sum(r["state"] == k for r in rows[side]) for k in ("pass", "fail", "struck", "refused", "pending")}}
for side in S.SIDES:
    for row in rows[side]:
        row["why"] = why(row)
out = {"made_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "complete": all(best[s]["pending"] == 0 for s in S.SIDES) and any(rows[s] for s in S.SIDES),
       "rules": __doc__.split("The rules, in the numbering of TASK.md:")[1].split("\n\n")[0].strip(), "best": best, "rows": rows}
os.makedirs(os.path.dirname(os.path.abspath(WRITE)), exist_ok=True)
with open(WRITE + ".new", "w") as f:
    json.dump(out, f, indent=1)
os.replace(WRITE + ".new", WRITE)
for side in S.SIDES:
    for row in rows[side]:
        same = f" (= {row['same_as']})" if row["same_as"] else ""
        again = (row.get("measured") or {}).get("reproduced")
        print(f"{row['name']}{same} {row['qps'] or 0:7.0f} {S.UNIT}  {row['state']:8s} {row['why'][:300]}" + (f"  [re-created: {100 * again:.0f}% of the recorded speed]" if again and again < 0.9 else ""))
    b = best[side]
    print(f"== {side}: start {b['start'] or 0:.0f}, best {b['best'] or 0:.0f}, best passing every check {b['best_passing'] or 0:.0f}; {b['counts']}")
print(f"wrote {WRITE}; complete: {out['complete']}")
