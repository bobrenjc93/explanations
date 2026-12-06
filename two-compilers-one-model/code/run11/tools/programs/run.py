#!/usr/bin/env python
"""run.py: the programs check (RULES.md, "The checks") of one side's state on one directory of programs.

    python -I -B -W ignore tools/programs/run.py --side SIDE --tree TREE --config CONFIG --suite DIR --out PATH

SIDE is tc or vm (and, for whoever keeps the suite: eager, the function as written held against itself, and memo,
the fake of sensitivity.py). TREE is a directory with a torch/ package: every process imports torch from it. CONFIG is
the side's config.py: it and the modules of TREE/reusable/ are READ for compiler-level settings (pc_settings.py), which
are applied before anything is compiled; what was taken over and what was not is printed and is in the result.

Every program of DIR (every *.py; a program is tasksrc/programs/README.md's) is run in a process of its own per
FORM (one.py). For tc two forms: `inductor` (torch.compile(fn) at its defaults) and `aot_eager` (the front end, its
guards and AOTAutograd, no Inductor code); --backend names one of them alone. For vm two: `regions` (regions as the
engine makes them) and `one-op` (the engine's smallest region size set to one operator). A program that crashes or
hangs (--timeout seconds per process, default 180) takes nothing else down: with --isolation fork (the default) a
program's process is a fork of ONE process that has imported torch of TREE and compiled nothing; with --isolation
spawn it is a fresh interpreter (slower by the import of torch for every program; the verdicts are the same).

A program is `right` when every form that judged it found every record equal to the function's as written and at
least one form judged it; `WRONG` when a record differs in any form, or the process ended or was stopped behind the
reference; `undetermined` when nothing judged it (the function as written did not run to the schedule's end; no
compiled code was held when the first change was made, in any form: such a run tests nothing and is not counted
as right).

PATH is a JSON: {"failed": the number of WRONG programs, "counts": {"right", "WRONG", "undetermined"},
"settings": {"applied", "not_applied", "not_taken"}, "programs": {name: {"outcome", "kind", "why", "forms": {...}}},
...}. Beside it PATH[:-5] + ".log" has what every process printed. Exit status: 0 nothing WRONG, 1 something WRONG,
2 the check could not run (then there is no PATH).

The environment is the caller's (CUDA_VISIBLE_DEVICES is set empty: this check is CPU only; one thread per process).
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_settings  # noqa: E402

sys.path.remove(HERE)
FORMS = {"tc": ("inductor", "aot_eager"), "vm": ("regions", "one-op"), "eager": ("as-written",), "memo": ("exact",)}
SAID = {"regions": "regions as the engine makes them", "one-op": "the smallest region size set to one operator",
        "inductor": "torch.compile(fn) at its defaults", "aot_eager": "backend aot_eager: the front end, its guards and AOTAutograd, no Inductor code"}


def descendants(pid):
    """pid and every process below it, from /proc."""
    children = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as f:
                    parent = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            children.setdefault(parent, []).append(int(entry))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += children.get(p, [])
    return out


def stop(pid):
    for p in descendants(pid):
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def with_parent():
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: a process ends with this one


def environment():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        env[k] = "1"
    return env


def one(command, log, env):
    with open(log, "w") as f:
        return subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, preexec_fn=with_parent)


def ended(stem, how, seconds):
    """The result of one process of one program: what it wrote, or what its end says where it wrote no verdict."""
    try:
        with open(stem + ".json") as f:
            r = json.load(f)
    except (OSError, ValueError):
        r = {"stage": "start"}
    if r.get("stage") != "done":
        if r.get("stage") == "compiled" and not r.get("reference_error"):
            r.update(outcome="WRONG", why=f"the process {how} behind the function as written, which ran to the schedule's end")
        elif r.get("stage") == "compiled":
            r.update(outcome="undetermined", why=f"the function as written did not run to the schedule's end: {r['reference_error']}")
        else:
            r.update(outcome="undetermined", why=f"the process {how} before the function as written had run")
        r["flags"] = ["the-process-did-not-end"]
    r["seconds"] = seconds
    return r


def command(a, settings_file):
    base = [sys.executable, "-I", "-B", "-W", "ignore", os.path.join(HERE, "one.py"), "--side", a.side, "--tree", a.tree, "--warm", str(a.warm)]
    return base + (["--settings", settings_file] if settings_file else [])


def spawned(jobs, a, work, settings_file, env, say):
    """Every (name, path, form) in a fresh interpreter of its own, a.jobs at a time. Returns {(name, form): result}."""
    results, running, todo = {}, {}, list(jobs)
    while todo or running:
        while todo and len(running) < a.jobs:
            name, path, form = todo.pop(0)
            stem = os.path.join(work, f"{name}.{form}")
            process = one(command(a, settings_file) + ["--program", path, "--form", form, "--out", stem + ".json"], stem + ".log", env)
            running[process.pid] = (process, name, form, stem, time.time())
        time.sleep(0.02)
        for pid, (process, name, form, stem, began) in list(running.items()):
            rc, late = process.poll(), time.time() - began > a.timeout
            if rc is None and not late:
                continue
            if rc is None:
                stop(pid)
                process.wait()
            del running[pid]
            how = f"was stopped after {a.timeout:.0f} s" if late and rc is None else (f"ended with signal {-rc}" if rc < 0 else f"ended with status {rc}")
            r = results[name, form] = ended(stem, how, round(time.time() - began, 2))
            if a.verbose:
                say(f"  [{len(results)}/{len(jobs)}] {name} [{form}]: {r['outcome']}{': ' + r['why'] if r.get('why') else ''}")
    return results


def forks(jobs, a, work, settings_file, env, say, announce):
    """Every (name, path, form) in a fork of ONE process that has imported torch of the tree (one.py --master).
    Returns {(name, form): result}, or None when that process could not do its work."""
    spec = os.path.join(work, "jobs.json")
    with open(spec, "w") as f:
        json.dump({"jobs": jobs, "work": work, "parallel": a.jobs, "timeout": a.timeout}, f)
    master = one(command(a, settings_file) + ["--master", spec], os.path.join(work, "master.log"), env)
    ends, seen, moved = os.path.join(work, "ends.jsonl"), 0, time.time()
    while master.poll() is None:
        time.sleep(0.2)
        announce()
        size = os.path.getsize(ends) if os.path.exists(ends) else 0
        if size != seen:
            seen, moved = size, time.time()
        if time.time() - moved > a.timeout + 120:  # nothing ended for longer than any program may take
            stop(master.pid)
            master.wait()
    results = {}
    if os.path.exists(ends):
        with open(ends) as f:
            for line in f:
                e = json.loads(line)
                stem = os.path.join(work, f"{e['name']}.{e['form']}")
                r = results[e["name"], e["form"]] = ended(stem, e["how"], e["seconds"])
                if a.verbose:
                    say(f"  {e['name']} [{e['form']}]: {r['outcome']}{': ' + r['why'] if r.get('why') else ''}")
    if master.returncode != 0:
        with open(os.path.join(work, "master.log")) as f:
            say(f"programs: the process that forks the programs' processes ended with status {master.returncode}:\n{f.read()[-2000:]}")
        if not results:
            return None
        for name, _, form in jobs:
            results.setdefault((name, form), {"outcome": "undetermined", "why": "not run: the process that forks the programs' processes ended first", "flags": ["not-run"]})
    return results


def merge(name, kind_of, forms):
    """One program's verdict from its forms' (see the module's docstring)."""
    outcomes = [r["outcome"] for r in forms.values()]
    if "WRONG" in outcomes:
        outcome = "WRONG"
        why = "; ".join(f"[{f}] {r['why']}" for f, r in forms.items() if r["outcome"] == "WRONG")
    elif "right" in outcomes:
        outcome, why = "right", ""
    else:
        outcome = "undetermined"
        why = "; ".join(f"[{f}] {r.get('why', '')}" for f, r in forms.items())
    flags = sorted({f"{form}: {flag}" for form, r in forms.items() for flag in r.get("flags", [])})
    return {"outcome": outcome, "kind": kind_of, "why": why, "flags": flags, "forms": forms}


def check(a, say=print):
    """Runs the check as the arguments say; returns the result (a dict), or None when it could not run."""
    forms = tuple(a.forms.split(",")) if a.forms else ((a.backend,) if a.side == "tc" and a.backend != "both" else FORMS[a.side])
    programs = sorted(f for f in os.listdir(a.suite) if f.endswith(".py") and not f.startswith("_"))
    if a.only:
        programs = [f for f in programs if any(o in f for o in a.only.split(","))]
    if not programs:
        say(f"programs: no program in {a.suite}")
        return None
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="programs_", dir=out_dir)
    env, started = environment(), time.time()
    try:
        taken, not_taken = pc_settings.read(a.side, a.config, a.tree) if a.side in ("tc", "vm") else ([], [])
        settings_file = os.path.join(work, "settings.json")
        with open(settings_file, "w") as f:
            json.dump(taken, f)
        probed = {}

        def announce():
            """What the check runs and the settings it took over, said once the tree was imported and they were tried."""
            if probed or not os.path.exists(os.path.join(work, "probe.json")):
                return
            with open(os.path.join(work, "probe.json")) as f:
                probed.update(json.load(f))
            settings = probed["settings"]
            settings["not_taken"] = not_taken + settings["not_taken"]
            say(f"programs check, side {a.side}: {len(programs)} programs of {a.suite}, torch of {os.path.dirname(probed['torch'])}")
            say("  each program " + " AND ".join(f"[{f}] {SAID.get(f, f)}" for f in forms))
            if a.side in ("tc", "vm"):
                say(f"  settings taken over from {a.config} and {os.path.join(a.tree, 'reusable')}/: {len(settings['applied'])}")
                for line in settings["applied"]:
                    say(f"    {line}")
                for line in settings["not_applied"]:
                    say(f"    COULD NOT BE APPLIED: {line}")
                say(f"  NOT taken over (the check does not see them): {len(settings['not_taken'])}")
                for line in settings["not_taken"]:
                    say(f"    {line}")

        jobs = [(os.path.splitext(f)[0], os.path.join(a.suite, f), form) for f in programs for form in forms]
        if a.isolation == "spawn":
            # The tree and the settings, tried once before any program: a tree that does not import ends the check here.
            probe = one(command(a, settings_file) + ["--probe", "--out", os.path.join(work, "probe.json")], os.path.join(work, "master.log"), env)
            try:
                probe.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                stop(probe.pid)
                probe.wait()
            announce()
            results = spawned(jobs, a, work, settings_file, env, say) if probed else None
        else:
            results = forks(jobs, a, work, settings_file, env, say, announce)
            announce()
        if not probed or results is None:
            say(f"programs: NOT RUN: torch of {a.tree} could not be imported, or the settings could not be tried:")
            try:
                with open(os.path.join(work, "master.log")) as f:
                    say(f.read()[-3000:])
            except OSError:
                pass
            return None
        seconds = time.time() - started
        result = {"side": a.side, "tree": a.tree, "config": a.config, "suite": a.suite, "forms": list(forms), "warm": probed["warm"], "isolation": a.isolation,
                  "torch": probed["torch"], "settings": probed["settings"], "programs": {}, "seconds": round(seconds, 1), "jobs": a.jobs}
        with open(a.out[:-5] + ".log" if a.out.endswith(".json") else a.out + ".log", "w") as log:
            for f in programs:
                name = os.path.splitext(f)[0]
                mine = {form: results[name, form] for form in forms}
                kind = next((r.get("kind") for r in mine.values() if r.get("kind")), None)
                result["programs"][name] = merge(name, kind, mine)
                for form in forms:
                    log.write(f"==== {name} [{form}]: {mine[form]['outcome']}\n")
                    try:
                        with open(os.path.join(work, f"{name}.{form}.log")) as part:
                            log.write(part.read().rstrip() + "\n")
                    except OSError:
                        pass
        counts = {k: sum(1 for p in result["programs"].values() if p["outcome"] == k) for k in ("right", "WRONG", "undetermined")}
        result["counts"], result["failed"] = counts, counts["WRONG"]
        result["compiled_before_change"] = {form: sum(1 for p in result["programs"].values() if p["forms"][form].get("compiled_before_change")) for form in forms}
        with open(a.out + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        if not a.quiet:
            for name, p in result["programs"].items():
                if p["outcome"] == "WRONG":
                    say(f"  WRONG {name} ({p['kind']}): {p['why'][:600]}")
            for name, p in result["programs"].items():
                if p["outcome"] == "undetermined":
                    say(f"  undetermined {name}: {p['why'][:300]}")
        held = ", ".join(f"[{form}] {n}" for form, n in result["compiled_before_change"].items())
        say(f"programs: {counts['right']} right, {counts['WRONG']} WRONG, {counts['undetermined']} undetermined (they judge nothing) of {len(programs)}; "
            f"compiled code held and run before the first change: {held}; {seconds:.0f} s, {a.jobs} processes at a time")
        return result
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", required=True, choices=tuple(FORMS))
    p.add_argument("--tree", required=True)
    p.add_argument("--config")
    p.add_argument("--suite", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", default=os.environ.get("HILL_PROGRAMS_TC_BACKEND") or "aot_eager", choices=("both", "inductor", "aot_eager"),
                   help="side tc: the forms to run (default aot_eager, as the side's README says; HILL_PROGRAMS_TC_BACKEND sets another default)")
    p.add_argument("--forms", help="the forms to run, with commas (vm: regions,one-op; memo: the policies)")
    p.add_argument("--jobs", type=int, default=min(len(os.sched_getaffinity(0)), 8), help="processes at a time (default: the cores this process may use, at most 8)")
    p.add_argument("--isolation", default="fork", choices=("fork", "spawn"),
                   help="fork: a program's process is a fork of one process that imported torch of the tree (the default); spawn: a fresh interpreter per program")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--warm", type=int, default=30, help="the calls of one t.warm() (vm: at least the configured `regions at` + 6)")
    p.add_argument("--only", help="only the programs whose file name has one of these, with commas")
    p.add_argument("--keep", action="store_true", help="keep the directory of the processes' own files beside PATH")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    a.tree, a.suite, a.out = os.path.abspath(a.tree), os.path.abspath(a.suite), os.path.abspath(a.out)
    a.config = os.path.abspath(a.config) if a.config else None
    if a.side in ("tc", "vm") and not a.config:
        p.error("--config is needed for side tc and vm")
    return a


if __name__ == "__main__":
    args = arguments()
    r = check(args)
    sys.exit(2 if r is None else (1 if r["failed"] else 0))
