#!/usr/bin/env python
"""one.py: the processes of the programs check (run.py starts them; a program can be run by hand with the first form).

    python -I -B -W ignore one.py --program FILE.py --side tc|vm|eager|memo --form FORM --tree TREE --out FILE.json
                                  [--settings FILE.json] [--warm N]
        ONE program under ONE adapter in this process. FORM: for tc the backend (aot_eager, inductor); for vm
        `regions` or `one-op`; for memo the policy (pc_adapters.POLICIES); for eager anything.
    python -I -B -W ignore one.py --master JOBS.json --side SIDE --tree TREE [--settings FILE.json] [--warm N]
        Many programs, each in a process of its own that is a FORK of this one: torch of TREE is imported once, here,
        and nothing is compiled here. JOBS.json: {"jobs": [[name, program, form], ...], "work": DIR, "parallel": N,
        "timeout": SECONDS}. Per job DIR/NAME.FORM.json and .log; one line per ended job in DIR/ends.jsonl;
        DIR/probe.json when the settings have been tried.

What a process of one program does: it forks, and the child runs the program with the function as written (the
reference: nothing of a compiler and nothing the other copy changes for the whole process reaches it). The parent
then applies the settings, hands the function to the adapter, runs the schedule and compares the two lists of records.
Its --out is written twice: when the reference has ended (so that a crash behind it is known to be the compiler's),
and at the end.
"""
import argparse
import ctypes
import hashlib
import json
import os
import pickle
import signal
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_adapters  # noqa: E402
import pc_harness  # noqa: E402
import pc_settings  # noqa: E402

sys.path.remove(HERE)
WARM_CAP = 400  # a configured `regions at` beyond this is not followed: the run then says that no region ran

PRIME = '''"""Not a program of the suite: the master runs it once, in a process of its own, to learn which modules a
program's process imports (it then imports them itself, so that its forks need not)."""
import torch

KIND = "global-rebound"
K = 2.0


def fn(x):
    y = torch.relu(x * K + 1.0) - 0.5
    return (y * y).sum(0)


def schedule(t):
    global K
    x = torch.arange(6.0).reshape(2, 3)
    t.warm(x)
    K = 3.0
    t.call(x)
    t.call(torch.arange(8.0).reshape(4, 2))
'''


def write(path, data):
    if not path:
        return
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1, default=repr)
    os.replace(path + ".tmp", path)


def with_parent():
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: it ends with its parent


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


def forked(work):
    """Runs work() in a fork and returns what it returned (pickled through a pipe), or None with how it ended."""
    r, w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.close(r)
            with_parent()
            out = work()
            with os.fdopen(w, "wb") as f:
                pickle.dump(out, f)
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        data = f.read()
    _, status = os.waitpid(pid, 0)
    if not data:
        return None, f"signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"status {os.WEXITSTATUS(status)}"
    return pickle.loads(data), None


def reference(path, warm):
    """The program with the function as written, in a fork of this process."""
    out, how = forked(lambda: pc_harness.run_copy(path, pc_adapters.Eager().make, warm))
    if out is None:
        return {"records": [], "messages": {}, "calls": 0, "first_change": None, "before": None, "end": None, "kind": None,
                "error": f"the process of the function as written ended with {how} and no result"}
    return out


class State:
    """What is the same for every program of a run: the side, its settings as read, for vm the pass list."""

    def __init__(self, side, tree, settings, warm):
        self.side = side
        self.torch = pc_harness.select_tree(tree)
        self.torch.set_num_threads(1)
        self.taken = json.load(open(settings)) if settings else []
        self.settings = {"applied": [], "not_applied": [], "not_taken": []}
        self.warm, self.passes = warm, None
        if side == "vm":
            self.passes, applied, not_applied, not_taken = pc_settings.vm_passes(self.taken)
            self.settings.update(applied=applied, not_applied=not_applied, not_taken=not_taken)
            at = next((q.at for q in self.passes if type(q).__name__ == "Regions"), None)
            if at is not None:
                self.warm = max(warm, min(at + 6, WARM_CAP))

    def probe(self):
        """Applies the settings (in a process that is given up afterwards) and says what could be applied."""
        settings = {k: list(v) for k, v in self.settings.items()}
        if self.side in ("tc", "vm"):
            for when in ("before", "after") if self.side == "vm" else ("before",):
                applied, not_applied = pc_settings.apply(self.side, self.taken, when)
                settings["applied"] += applied
                settings["not_applied"] += not_applied
        return {"stage": "done", "settings": settings, "warm": self.warm, "torch": self.torch.__file__, "version": self.torch.__version__,
                "threads": len(os.listdir("/proc/self/task"))}

    def job(self, program, form, out):
        """One program under one form, in THIS process (which is given up afterwards)."""
        start = time.time()
        name = os.path.splitext(os.path.basename(program))[0]
        settings = {k: list(v) for k, v in self.settings.items()}
        result = {"program": name, "side": self.side, "form": form, "warm": self.warm, "stage": "reference"}
        ref = reference(program, self.warm)
        result.update(stage="compiled", kind=ref["kind"], reference_error=ref["error"])
        write(out, result)
        if ref["error"] and ref.get("traceback"):
            print(f"the function as written:\n{ref['traceback']}", flush=True)
        if self.side in ("tc", "vm"):
            applied, not_applied = pc_settings.apply(self.side, self.taken, "before")
            settings["applied"] += applied
            settings["not_applied"] += not_applied
        if self.side == "tc":
            adapter = pc_adapters.TC(form or "aot_eager")
        elif self.side == "vm":
            adapter = pc_adapters.VM(form or "regions", self.passes, self.taken)
        elif self.side == "memo":
            adapter = pc_adapters.Memo(form or "exact")
        else:
            adapter = pc_adapters.Eager()
        got = pc_harness.run_copy(program, adapter.make, self.warm)
        if self.side == "vm":
            settings["applied"] += adapter.applied
            settings["not_applied"] += adapter.not_applied
        if got["error"] and got.get("traceback"):
            print(f"under {self.side} {form}:\n{got['traceback']}", flush=True)
        outcome, why, detail = pc_harness.compare(ref, got)
        detail["reference_digest"] = hashlib.sha256(repr(ref["records"]).encode()).hexdigest()[:16]  # the same in every run of a
        detail["digest"] = hashlib.sha256(repr(got["records"]).encode()).hexdigest()[:16]  # program that is deterministic
        before = got["before"] or {}
        flags = []
        if outcome == "right" and not before.get("compiled"):
            outcome = "undetermined"
            why = {"vm": "no region had run when the first change was made", "tc": "no frame was compiled when the first change was made"}.get(self.side, "nothing was compiled")
            flags.append("nothing-compiled-before-the-first-change")
        if before.get("fallback"):
            flags.append("a-frame-fell-back-before-the-first-change")
        if before.get("not_on_the_vm"):
            flags.append("not-on-the-vm")
        result.update(stage="done", outcome=outcome, why=why, compiled_before_change=bool(before.get("compiled")), before=before, end=got["end"],
                      flags=flags, settings=settings, seconds=round(time.time() - start, 2), **detail)
        write(out, result)
        print(f"{name} [{self.side} {form}]: {outcome}{': ' + why if why else ''}; before the first change {before}; at the end {got['end']}", flush=True)


def master(state, spec):
    """Every job of ``spec`` in a fork of this process, ``parallel`` at a time."""
    work, timeout = spec["work"], float(spec["timeout"])
    probed, how = forked(state.probe)
    if probed is None:
        raise SystemExit(f"programs: the settings could not be tried (the process ended with {how})")
    write(os.path.join(work, "probe.json"), probed)
    if len(os.listdir("/proc/self/task")) != 1:
        raise SystemExit("programs: this process has more than one thread behind `import torch`: it cannot be forked (run.py --isolation spawn)")
    # The modules a program's process imports, learned from one that ran: imported here, once, for every fork.
    prime = os.path.join(work, "_prime.py")
    with open(prime, "w") as f:
        f.write(PRIME)

    def primed():
        state.job(prime, spec["jobs"][0][2], os.path.join(work, "_prime.json"))
        return [m for m in sys.modules if m != "_prime"]

    sys.stdout.flush()
    saved = os.dup(1), os.dup(2)
    with open(os.path.join(work, "_prime.log"), "w") as log:  # what the priming run prints is not the check's
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            modules, how = forked(primed)
        finally:
            sys.stdout.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
    import importlib

    for m in modules or []:
        if m not in sys.modules:
            try:
                importlib.import_module(m)
            except BaseException:
                pass
    todo, running = list(spec["jobs"]), {}
    with open(os.path.join(work, "ends.jsonl"), "a") as ends:
        while todo or running:
            while todo and len(running) < int(spec["parallel"]):
                name, program, form = todo.pop(0)
                stem = os.path.join(work, f"{name}.{form}")
                sys.stdout.flush()
                sys.stderr.flush()
                pid = os.fork()
                if pid == 0:
                    code = 1
                    try:
                        with_parent()
                        fd = os.open(stem + ".log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                        os.dup2(fd, 1)
                        os.dup2(fd, 2)
                        os.close(fd)
                        ends.close()
                        state.job(program, form, stem + ".json")
                        code = 0
                    except BaseException:
                        traceback.print_exc()
                    finally:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os._exit(code)
                running[pid] = (name, form, time.time())
            time.sleep(0.005)
            for pid, (name, form, began) in list(running.items()):
                done, status = os.waitpid(pid, os.WNOHANG)
                late = time.time() - began > timeout
                if not done and not late:
                    continue
                if not done:
                    stop(pid)
                    _, status = os.waitpid(pid, 0)
                    how = f"was stopped after {timeout:.0f} s"
                else:
                    how = f"ended with signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"ended with status {os.WEXITSTATUS(status)}"
                del running[pid]
                ends.write(json.dumps({"name": name, "form": form, "how": how, "seconds": round(time.time() - began, 2)}) + "\n")
                ends.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program")
    p.add_argument("--master")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--side", required=True, choices=("tc", "vm", "eager", "memo"))
    p.add_argument("--form", default="")
    p.add_argument("--tree", required=True)
    p.add_argument("--settings")
    p.add_argument("--warm", type=int, default=pc_harness.WARM)
    p.add_argument("--out")
    a = p.parse_args()
    state = State(a.side, a.tree, a.settings, a.warm)
    if a.master:
        with open(a.master) as f:
            master(state, json.load(f))
    elif a.probe:
        write(a.out, state.probe())
    else:
        state.job(os.path.abspath(a.program), a.form, a.out)


if __name__ == "__main__":
    main()
