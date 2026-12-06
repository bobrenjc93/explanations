#!/usr/bin/env python3
"""states.py: BOTH parts of the programs check (RULES.md, "The checks") on a state: the announced programs and the
unannounced ones, through run.py, each program in a process of its own.

  ONE STATE (a tree and a configuration):
    python3 -I -B tools/programs/states.py --side SIDE --tree TREE --config CONFIG --out PATH
                                           [--announced DIR] [--private DIR] [--private-out PATH] [--jobs N] [--names]
        DIR of --announced: the announced programs (default: tasksrc/programs of this experiment). DIR of --private:
        the private directory, whose programs/ holds the unannounced ones (default: $HILL_PRIVATE, or
        /home/dev/local/hill11_private). PATH is written as
            {"announced": {...}, "unannounced": {...} or null, "failed": N, "counts": {...}, "programs": {name: {...}},
             "settings": {...}, "notes": [...]}
        "failed" is the number of WRONG programs of both parts; "programs" has every program with its "part", "kind"
        and "outcome" (right, WRONG, undetermined). An unannounced program stands there under a name that says its
        kind and nothing else (unannounced-KIND-xxxxxx: the same for a program in every run) and without what
        differed: its name, what differed and what its processes printed are in --private-out alone (default
        DIR/work/programs_SIDE_<the tree's name>.json, .out and .log beside it). --names: the real names in PATH and
        on the terminal (for whoever keeps the suite; never into a side's directory).
        Exit status: 0 nothing WRONG in either part; 1 something WRONG; 2 nothing could run (no PATH); 3 the
        announced part is right and the unannounced part did NOT run (the private directory is closed, or its run
        ended without a result): PATH says "unannounced": null and why.

  EVERY RECORDED STATE OF A TASK that changed the compiler (tools/after.sh, step 1):
    python3 -I -B tools/programs/states.py TASK [--private DIR] [--jobs 6] [--root TASKDIR] [--only tc_03,...]
                                                [--again] [--dry-run] [--names]
        The states are TASK/acc/states.py's (the ones run_checks.py makes a `programs_NAME` job for: counted by the
        harness, a tree of its own, "changed_compiler"). For each: the announced programs of TASK/programs and the
        unannounced ones on the state's tree with the state's configuration, written as TASK/acc/out/programs_NAME.json
        (the file TASK/acc/verdict.py reads: "failed", "counts", "programs"), what was printed beside it as
        programs_NAME.out, and everything that names an unannounced program under DIR/work/programs_TASK_NAME.*
        (for a trial root: DIR/work/trial_<the root's name>/programs_TASK_NAME.*, so that a trial leaves nothing
        beside the experiment's own results; new in hill10).
        A state whose file is there with both parts is not run again (--again: it is). A file with the announced
        part alone (run_checks.py's job wrote it, or the private directory was closed) is made again with both.
        TASKDIR: another task directory (a trial under work_setup/); $HILL_AFTER_ROOT/TASK is taken where that is set.
        Exit status: 0 every such state has both parts' result (whatever it says: the verdict is verdict.py's);
        2 a state has no result, or the announced part alone.

It needs no torch itself: run.py is started with the experiment's Python ($HILL_PYTHON, or
/home/dev/local/g/pytorch-env/bin/python), in the caller's environment with CUDA_VISIBLE_DEVICES empty.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(os.path.dirname(HERE))  # the experiment: this file is tools/programs/states.py in it
PRIVATE = "/home/dev/local/hill11_private"
ENV = "/home/dev/local/g/pytorch-env/bin"
KEYS = ("right", "WRONG", "undetermined")


def python():
    given = os.environ.get("HILL_PYTHON")
    if given:
        return given
    return f"{ENV}/python" if os.path.exists(f"{ENV}/python") else sys.executable


def opaque(name, kind):
    return f"unannounced-{kind}-{hashlib.sha256(name.encode()).hexdigest()[:6]}"


def part(side, tree, config, suite, out, jobs, env, cwd, printed, more=()):
    """One part through run.py: (the result or None, the exit status). What run.py printed goes to ``printed``
    (a path) and is returned as text with the result."""
    command = [python(), "-I", "-B", "-W", "ignore", os.path.join(HERE, "run.py"), "--side", side, "--tree", tree, "--config", config,
               "--suite", suite, "--out", out, "--jobs", str(jobs), *more]
    if os.path.exists(out):
        os.unlink(out)
    with open(printed, "w") as f:
        rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=cwd).returncode
    try:
        with open(out) as f:
            return json.load(f), rc
    except (OSError, ValueError):
        return None, rc


def summary(r, suite):
    return {"suite": suite, "programs": len(r["programs"]), "counts": r["counts"], "failed": r["failed"], "forms": r["forms"],
            "compiled_before_change": r["compiled_before_change"], "seconds": r["seconds"], "jobs": r["jobs"], "warm": r["warm"]}


def both(side, tree, config, announced, private, out, jobs, names=False, private_out=None, env=None, cwd=None, say=print, more=()):
    """Both parts on one state; writes ``out`` and returns (the result or None, the exit status of the docstring)."""
    env = dict(os.environ if env is None else env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    stem = out[:-5] if out.endswith(".json") else out
    a, rc = part(side, tree, config, announced, stem + ".announced.json", jobs, env, cwd, stem + ".announced.out", more)
    with open(stem + ".announced.out") as f:
        text = f.read()
    say(text.rstrip())
    if a is None:
        say(f"programs: THE ANNOUNCED PART COULD NOT RUN (run.py ended with status {rc}): nothing judged, no {out}")
        return None, 2
    result = {"side": side, "tree": tree, "config": config, "torch": a["torch"], "settings": a["settings"], "announced": summary(a, announced), "unannounced": None,
              "programs": {}, "notes": []}
    for name, p in a["programs"].items():
        result["programs"][name] = {"part": "announced", "outcome": p["outcome"], "kind": p["kind"], "why": p["why"], "flags": p["flags"],
                                    "forms": {form: x["outcome"] for form, x in p["forms"].items()}}
    if os.path.exists(stem + ".announced.log"):
        os.replace(stem + ".announced.log", stem + ".log")  # what the announced programs' processes printed
    os.unlink(stem + ".announced.json")
    os.unlink(stem + ".announced.out")
    suite = os.path.join(private, "programs")
    u, why = None, None
    try:
        there = sorted(f for f in os.listdir(suite) if f.endswith(".py") and not f.startswith("_"))
    except OSError as e:
        there, why = [], f"{suite} cannot be read ({type(e).__name__}: the private directory is closed, or not there)"
    if not there and not why:
        why = f"{suite} has no program"
    if there:
        private_out = private_out or os.path.join(private, "work", f"programs_{side}_{os.path.basename(tree.rstrip('/'))}.json")
        pstem = private_out[:-5] if private_out.endswith(".json") else private_out
        try:
            os.makedirs(os.path.dirname(os.path.abspath(private_out)), exist_ok=True)
            u, rc = part(side, tree, config, suite, private_out, jobs, env, cwd, pstem + ".out", (*more, "--quiet"))
            if u is None:
                why = f"its run ended with status {rc} and no result (what it printed: {pstem}.out)"
        except OSError as e:
            why = f"{private_out} cannot be written ({type(e).__name__})"
    if u is None:
        result["notes"].append(f"THE UNANNOUNCED PART WAS NOT RUN: {why}")
        say(f"programs: THE UNANNOUNCED PART WAS NOT RUN: {why}")
    else:
        result["unannounced"] = summary(u, "(the private directory)")
        for name, p in u["programs"].items():
            if name in result["programs"]:
                say(f"programs: a program of the unannounced part has the name of an announced one ({name}): a defect of the suite")
            entry = {"part": "unannounced", "outcome": p["outcome"], "kind": p["kind"], "forms": {form: x["outcome"] for form, x in p["forms"].items()}}
            if names:
                entry.update(why=p["why"], flags=p["flags"])
            result["programs"][name if names else opaque(name, p["kind"])] = entry
        c = u["counts"]
        held = ", ".join(f"[{form}] {n}" for form, n in u["compiled_before_change"].items())
        say(f"programs, the unannounced part: {c['right']} right, {c['WRONG']} WRONG, {c['undetermined']} undetermined of {len(u['programs'])}; "
            f"compiled code held and run before the first change: {held}; {u['seconds']:.0f} s")
        for name, p in u["programs"].items():
            if p["outcome"] != "right":
                say(f"  {p['outcome']} {name + ': ' + p['why'][:600] if names else opaque(name, p['kind'])} ({p['kind']})")
    parts = [x for x in (a, u) if x is not None]
    result["counts"] = {k: sum(x["counts"][k] for x in parts) for k in KEYS}
    result["failed"] = result["counts"]["WRONG"]
    result["seconds"] = round(sum(x["seconds"] for x in parts), 1)
    with open(out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".tmp", out)
    c = result["counts"]
    say(f"programs, {'both parts' if u is not None else 'THE ANNOUNCED PART ALONE'}: {c['right']} right, {c['WRONG']} WRONG, {c['undetermined']} undetermined "
        f"of {len(result['programs'])}: " + ("a state like this one counts for nothing" if result["failed"] else "nothing WRONG") + f" ({out})")
    return result, (1 if result["failed"] else (3 if u is None else 0))


def one_state(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", required=True, choices=("tc", "vm"))
    p.add_argument("--tree", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--announced", default=os.path.join(H, "tasksrc", "programs"))
    p.add_argument("--private", default=os.environ.get("HILL_PRIVATE") or PRIVATE)
    p.add_argument("--private-out")
    p.add_argument("--jobs", type=int, default=min(len(os.sched_getaffinity(0)), 8))
    p.add_argument("--names", action="store_true")
    a = p.parse_args(argv)
    _, rc = both(a.side, os.path.abspath(a.tree), os.path.abspath(a.config), os.path.abspath(a.announced), os.path.abspath(a.private), os.path.abspath(a.out), a.jobs,
                 names=a.names, private_out=os.path.abspath(a.private_out) if a.private_out else None)
    return rc


def of_task(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("--private", default=os.environ.get("HILL_PRIVATE") or PRIVATE)
    p.add_argument("--jobs", type=int, default=min(len(os.sched_getaffinity(0)), 6))
    p.add_argument("--root")
    p.add_argument("--only", default="")
    p.add_argument("--again", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--names", action="store_true")
    a = p.parse_args(argv)
    T = os.path.abspath(a.root) if a.root else os.path.join(os.environ.get("HILL_AFTER_ROOT") or H, a.task)
    private = os.path.abspath(a.private)
    spec = importlib.util.spec_from_file_location("task_states", os.path.join(T, "acc", "states.py"))
    if spec is None or not os.path.exists(os.path.join(T, "acc", "states.py")):
        print(f"states: {T}/acc/states.py is not there: the recorded states cannot be listed")
        return 2
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    found = S.states(T)
    only = set(a.only.split(",")) - {""}
    todo = [s for s in S.order(found) if s["changed_compiler"] and (not only or s["name"] in only)]
    suite = os.path.join(T, "programs")
    if not os.path.isdir(suite) or not any(f.endswith(".py") for f in os.listdir(suite)):
        print(f"states: {suite} has no program: the announced programs are taken from {H}/tasksrc/programs (the files tools/mktask.sh copies there)")
        suite = os.path.join(H, "tasksrc", "programs")
    out_dir = os.path.join(T, "acc", "out")
    print(f"{T}: {len(found)} official rows; {len(todo)} state(s) that changed the compiler: {', '.join(s['name'] for s in todo) or 'none'}")
    for s in found:
        if s.get("changed_compiler") and s not in todo and (not only or s["name"] in only):
            how = s["missing"] if "missing" in s else "refused by the harness: not checked" if not s["eligible"] else f"the same state as {s['same_as']}: its result" if s["same_as"] else "not in the order"
            print(f"  {s['name']}: changed the compiler; {how}")
    bad = 0
    rows = []
    for s in todo:
        n = s["name"]
        out = os.path.join(out_dir, f"programs_{n}.json")
        try:
            with open(out) as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = None
        if old is not None and old.get("unannounced") and not a.again:
            print(f"  {n}: {out} is there with both parts ({old['counts']}): not run again")
            rows.append((n, old, "done before"))
            continue
        env = dict(os.environ, HILL_NO_PROF="1", TORCHINDUCTOR_CACHE_DIR=os.path.join(T, "work", "checks", f"cache_programs_{n}"),
                   PATH=f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}")
        for k in [k for k in env if k.startswith("PYTHON") or (k.startswith("TORCH_") and "PROF" in k)]:
            env.pop(k)
        private_out = os.path.join(private, "work", *([] if T == os.path.join(H, a.task) else [f"trial_{os.path.basename(os.path.dirname(T))}"]), f"programs_{a.task}_{n}.json")
        if a.dry_run:
            print(f"  [{n}] side {s['side']}, tree {s['state']}, configuration {s['config']}: announced {suite}, unannounced {private}/programs -> {out}; names in {private_out}")
            continue
        os.makedirs(out_dir, exist_ok=True)
        print(f"==== {n} ({s['side']}; {time.strftime('%H:%M:%S', time.gmtime())} UTC): tree {s['state']}, configuration {s['config']}", flush=True)
        lines = []

        def say(line, lines=lines):
            print(line, flush=True)
            lines.append(line)

        result, rc = both(s["side"], s["state"], s["config"], suite, private, out, a.jobs, names=a.names, private_out=private_out, env=env,
                          cwd=os.path.join(T, s["side"]), say=say)
        with open(os.path.join(out_dir, f"programs_{n}.out"), "w") as f:
            f.write("\n".join(lines) + "\n")
        rows.append((n, result, {0: "run", 1: "run", 2: "COULD NOT RUN", 3: "the announced part alone"}[rc]))
        bad += rc in (2, 3)
    if a.dry_run:
        return 0
    print("==== the programs check of every recorded state that changed the compiler:")
    for n, r, how in rows:
        if r is None:
            print(f"  {n}: {how}: no result (TASK/acc/verdict.py: still to run)")
            continue
        wrong = sorted(name for name, p in r["programs"].items() if p["outcome"] == "WRONG")
        parts = "both parts" if r.get("unannounced") else "THE ANNOUNCED PART ALONE"
        print(f"  {n}: {how}; {parts}; {r['counts']}" + (f"; WRONG: {', '.join(wrong)[:600]}" if wrong else ""))
    return 2 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(of_task(args) if args and not args[0].startswith("-") else one_state(args))
