#!/usr/bin/env python3
"""run_programs.py TASK SIDE [--no-record] [--backend B] [--jobs N]: THE UNANNOUNCED PART of the programs check on
SIDE's state AS IT IS NOW (its tree and its config.py), before the start: the runner tools/checkstart.sh looks for
in the private directory.

WHERE THIS FILE BELONGS: it is kept as tools/programs/private_run_programs.py and is to be COPIED to
<the private directory>/run_programs.py (checkstart.sh: `python3 -I $PRIV/run_programs.py TASK SIDE`). It names no
program: the programs are the *.py of <the private directory>/programs/.

What it does: the announced part's command of check.py with the other directory of programs: on the side's own
cores (cores.json), under the guard, tools/programs/run.py with --suite <private>/programs. The programs' names are
printed HERE, on this terminal, and written under <private>/work/ alone (start_programs_TASK_SIDE_STAMP.json, .log):
never into the side's directory. Then it records the verdict: `tools/checkstart.sh TASK SIDE --private-programs yes`
when no program is WRONG and at least one is right, `no` when one is WRONG; nothing when the check could not run
(--no-record: nothing in any case).

The private directory is $HILL_PRIVATE, or the directory this file is in when it has programs/, or
/home/dev/local/hill10_private. $HILL_CHECKSTART_ROOT (a trial under work_setup/) is taken as checkstart.sh takes it.
Exit status: 0 right, 1 a program WRONG, 2 it could not run.
"""
import json
import os
import subprocess
import sys
import time

H = "/home/dev/local/hill10"
HERE = os.path.dirname(os.path.abspath(__file__))
ENV = "/home/dev/local/g/pytorch-env/bin"


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    tasks = json.load(open(f"{H}/tasks.json"))
    if len(sys.argv) < 3 or sys.argv[1] not in tasks or sys.argv[2] not in ("tc", "vm"):
        sys.exit(f"run_programs.py TASK SIDE [--no-record]: TASK is one of {', '.join(tasks)}, SIDE is tc or vm")
    task, side = sys.argv[1:3]
    private = os.environ.get("HILL_PRIVATE") or (HERE if os.path.isdir(f"{HERE}/programs") else "/home/dev/local/hill10_private")
    suite = f"{private}/programs"
    if not os.path.isdir(suite) or not any(f.endswith(".py") and not f.startswith("_") for f in os.listdir(suite)):
        print(f"run_programs: {suite} has no program (or the private directory is closed: chmod 700 {private}): NOT run, nothing recorded")
        return 2
    root = os.environ.get("HILL_CHECKSTART_ROOT") or H
    if root != H and not os.path.abspath(root).startswith(f"{H}/work_setup/"):
        sys.exit(f"run_programs: HILL_CHECKSTART_ROOT names a directory under {H}/work_setup/")
    T = f"{os.path.abspath(root)}/{task}"
    D = f"{T}/{side}"
    if not os.path.isdir(f"{D}/tree") or not os.path.exists(f"{D}/config.py"):
        print(f"run_programs: {D} is not set up (tree/, config.py): NOT run, nothing recorded")
        return 2
    cores = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{H}/cores.json"))[task][side]
    os.makedirs(f"{private}/work", exist_ok=True)
    path = f"{private}/work/start_programs_{task}_{side}_{time.strftime('%m%d_%H%M%S', time.gmtime())}.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and not (k.startswith("TORCH_") and "PROF" in k)}
    env.update(CUDA_VISIBLE_DEVICES="", HILL_NO_PROF="1", TORCHINDUCTOR_CACHE_DIR=f"{private}/work/cache_{task}_{side}",
               PATH=f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}")
    more = [x for name in ("--backend", "--jobs") if arg(name) for x in (name, arg(name))]
    command = ["taskset", "-c", cores, "python3", "-I", f"{H}/tools/guard.py", "48", "1800",
               "python", "-I", "-B", "-W", "ignore", f"{H}/tools/programs/run.py", "--side", side, "--tree", f"{D}/tree", "--config", f"{D}/config.py",
               "--suite", suite, "--out", path, *more]
    rc = subprocess.run(command, env=env, cwd=D).returncode
    try:
        with open(path) as f:
            r = json.load(f)
    except (OSError, ValueError):
        print(f"run_programs: the unannounced part FAILED to run (status {rc}; 137 and 124 are the guard's: memory, time): nothing judged, nothing recorded")
        return 2
    c = r["counts"]
    wrong = sorted(n for n, p in r["programs"].items() if p["outcome"] == "WRONG")
    passed = not wrong and c["right"] > 0
    print(f"the unannounced part: {c['right']} right, {c['WRONG']} WRONG, {c['undetermined']} undetermined of {sum(c.values())}"
          + (f"; WRONG: {', '.join(wrong)}" if wrong else "") + f" (the whole result: {path}; what the compiler printed: {path[:-5]}.log)")
    if c["undetermined"]:
        print("  undetermined programs judge nothing: a defect of the suite on this state to look at (no region ran, or no frame was compiled, before the first change)")
    if "--no-record" in sys.argv:
        print(f"--no-record: NOT recorded (it would be: --private-programs {'yes' if passed else 'no'})")
    else:
        subprocess.run(["bash", f"{H}/tools/checkstart.sh", task, side, "--private-programs", "yes" if passed else "no"])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
