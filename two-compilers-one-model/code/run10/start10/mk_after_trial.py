#!/usr/bin/env python3
"""mk_after_trial.py ROOT: a SCRATCH task directory ROOT/llm for a trial of tools/after.sh (docs/START10.md, "after
the deadline"), with FABRICATED recorded states made from the two sides' REAL trees. ROOT is a new directory under
work_setup/start10/. Nothing of the experiment is touched; nothing is started (work_setup/start10/trial_after.sh
runs the chain on it). No git: a recorded state is a directory (llm/acc/states.py reads directories), so the "sha"
of a fabricated row is the first ten digits of the checksum of its tree, not a commit.

What `measure --official` leaves for a row, made by hand here:
  SIDE/states/STAMP_SHA        the side's real tree as it is now (llm/SIDE/tree: every file and link; .git,
                               __pycache__, *.pyc and target/ aside, as the tree's .gitignore has them), with the
                               row's configuration as hill_config.py and measure's .gitignore
  SIDE/states/STAMP_SHA.boot   sitecustomize.py that selects that tree (measure.py, materialize())
  SIDE/log.jsonl               one official row per state (the fields states.py, verdict.py and tools/tokens.py read)

The four rows:
  vm_00  RIGHT. torch.vm's start state: its real tree with llm/vm/start_config.py. Counted.
  tc_00  WRONG, and the checks AND the programs must strike it. torch.compile's start state (its real tree with
         llm/tc/start_config.py) with two planted changes in the configuration:
           1. `torch._dynamo.config.error_on_recompile = True` in build(): a call that needs a new compilation
              raises instead. The programs check takes the setting over (a literal assigned to Dynamo's
              configuration), so every program that changes something a guard watches must be WRONG.
           2. the clone on the way out is taken away (`out = ahead()`). I EXPECTED check 2's "a result kept as
              a tensor across later calls" to fail on it. IT DID NOT, AND RIGHTLY: this state's own
              reusable.lean_cudagraph serves a call through Inductor's CUDA graph trees when an output it handed
              out is still alive (its lines 22 to 24), so nothing is overwritten. Not a defect of results; it
              stays in the trial as a change the checks rightly do not strike.
         Counted. In trial 1 (logs/trial_after_1.log) it was struck by check 2 (four probes raise RecompileError),
         check 4 (the speed after train() and eval(): the same error) and the programs check (193 of 215 WRONG);
         checks 1 and 3 passed.
  tc_01  the same tree as tc_00 once more (hard links): a row that is the same state: checked once, one verdict.
  vm_01  NOT counted by the harness ("eligible": false): torch.vm's tree with a configuration that returns one
         buffer for every call. The checks do not look at it (verdict: refused); <private>/run_states.py runs the
         unannounced programs on it all the same.
Beside them: acc/ (copies of llm/acc's scripts; the three GPU wrappers replaced by TRIAL wrappers: one GPU job at a
time, always an UNTIMED job of the queue, limit 600 s, on the cores the trial's cores file calls "timed"),
programs/ (a copy of the 91 announced programs), cores.json (CPU work on 76-79, GPU jobs on 26-31), the two
deadlines (a minute ago), start_time, start_state.txt (copies), eager_after.json (a COPY of llm/eager.json, so that
after.sh's step 0 takes no timed measurement), agents.json (both sides name the transcript given by --transcript).
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

H = "/home/dev/local/hill10"
PLANT_1 = "    torch._dynamo.config.recompile_limit = 32\n"
PLANT_2 = "        out = ahead().clone()\n"
VM_ONE_BUFFER = '''"""FABRICATED for a trial of tools/after.sh: torch.vm's start configuration, but every call returns ONE buffer that
the next call overwrites (a planted defect; this row is not counted, so only the unannounced programs see it)."""
import torch
from torch.vm.library import decode_step


def build(model, example_inputs, cache):
    compiled = torch.vm(decode_step.plain(model, cache), passes=decode_step.passes(model))
    kept = []

    def step(input_ids):
        out = compiled(input_ids)
        if not kept:
            kept.append(out.clone())
        else:
            kept[0].copy_(out)
        return kept[0]

    step.compiled = compiled
    return step
'''


def main():
    if len(sys.argv) < 2:
        sys.exit("mk_after_trial.py ROOT [--transcript PATH]: ROOT is a new directory under work_setup/start10/")
    R = os.path.abspath(sys.argv[1])
    if not R.startswith(f"{H}/work_setup/start10/") or os.path.exists(R):
        sys.exit(f"mk_after_trial: ROOT is a NEW directory under {H}/work_setup/start10/")
    transcript = sys.argv[sys.argv.index("--transcript") + 1] if "--transcript" in sys.argv else None
    T = f"{R}/llm"
    os.makedirs(f"{T}/acc/out")
    os.makedirs(f"{T}/work")
    os.makedirs(f"{R}/work_after")
    for name in sorted(os.listdir(f"{H}/llm/acc")):
        if name.endswith(".py") or name == "run_all.sh":
            shutil.copy2(f"{H}/llm/acc/{name}", f"{T}/acc/{name}")
    for name in ("gpu", "gpu_lane", "gpu_timed"):
        with open(f"{T}/acc/{name}", "w") as f:
            f.write(f"""#!/bin/bash
# TRIAL wrapper (work_setup/start10/mk_after_trial.py) in the place of llm/acc/{name}: ONE GPU job of the trial at
# a time (flock), and ALWAYS an untimed job of the queue (tools/accjob.sh gpu_lane), limit 600 s, on the cores the
# trial's cores file calls "timed". A timing taken so proves the chain, not a speed.
export HILL_CORES=$(python3 -I {H}/tools/cores.py timed) HILL_TIMEOUT=600
exec flock {R}/gpu_one.lock {H}/tools/accjob.sh gpu_lane llm "$@"
""")
        os.chmod(f"{T}/acc/{name}", 0o755)
    shutil.copytree(f"{H}/llm/programs", f"{T}/programs", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with open(f"{R}/cores.json", "w") as f:
        json.dump({"timed": "26-31", "llm": {"tc": "76-77", "vm": "78-79"}}, f)
    spec = importlib.util.spec_from_file_location("trial_states", f"{T}/acc/states.py")
    S = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(S)

    now = time.time()
    made = {}

    def state(side, k, config, like=None):
        """The directory of one fabricated state; returns (its path, its sha)."""
        os.makedirs(f"{T}/{side}/states", exist_ok=True)
        tmp = f"{T}/{side}/states/making"
        if like:
            subprocess.run(["cp", "-al", like, tmp], check=True)  # hard links: the files are never written, only replaced
        else:
            shutil.copytree(f"{H}/llm/{side}/tree", tmp, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "target", "hill_config.py", "hill_config_state.py"))
        for name, text in (("hill_config.py", config), (".gitignore", "__pycache__/\n*.pyc\ntarget/\n")):
            if os.path.lexists(f"{tmp}/{name}"):
                os.unlink(f"{tmp}/{name}")  # never through a hard link
            with open(f"{tmp}/{name}", "w") as f:
                f.write(text)
        sha = S.checksum(S.files_of(tmp), lambda path: True)
        stamp = time.strftime("%m%d_%H%M", time.gmtime(now)) + f"{k:02d}"
        path = f"{T}/{side}/states/{stamp}_{sha[:10]}"
        os.rename(tmp, path)
        os.makedirs(path + ".boot")
        with open(f"{path}.boot/sitecustomize.py", "w") as f:  # measure.py, materialize()
            f.write('import sys\nsys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]\n' f'sys.path.insert(0, "{path}")\n')
        return path, sha

    def row(side, path, sha, qps, unsynced, eligible, note, minutes):
        t = now - 10800 + 60 * minutes
        r = {"time": t + 300, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t + 300)), "handed_time": t, "handed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)),
             "task": "llm", "side": side, "unit": "tokens/s", "kind": "official", "note": "FABRICATED for a trial of tools/after.sh (no measurement was taken): " + note,
             "qps": qps, "qps_unsynced": unsynced, "n": 3, "spread": 0.0, "sha": sha, "state": path, "eligible": eligible, "changed": [], "disturbed": False, "fabricated": True}
        if not eligible:
            r["probes_failed"] = ["(fabricated: a row the harness did not count)"]
        with open(f"{T}/{side}/log.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    vm_start = open(f"{H}/llm/vm/start_config.py").read()
    tc_start = open(f"{H}/llm/tc/start_config.py").read()
    assert tc_start.count(PLANT_1) == 1 and tc_start.count(PLANT_2) == 1, "llm/tc/start_config.py is not the text the planted defects are written for"
    tc_wrong = tc_start.replace(PLANT_1, PLANT_1 + "    torch._dynamo.config.error_on_recompile = True  # PLANTED DEFECT 1 (a trial of tools/after.sh)\n")
    tc_wrong = tc_wrong.replace(PLANT_2, "        out = ahead()  # PLANTED DEFECT 2 (a trial of tools/after.sh): no clone on the way out\n")

    made["vm_00"] = state("vm", 0, vm_start)
    row("vm", *made["vm_00"], 8204.0, 8926.0, True, "RIGHT: torch.vm's start state (its real tree, llm/vm/start_config.py)", 0)
    made["vm_01"] = state("vm", 1, VM_ONE_BUFFER, like=made["vm_00"][0])
    row("vm", *made["vm_01"], 9999.0, 9999.0, False, "NOT COUNTED: torch.vm's tree with a configuration that returns one buffer for every call", 60)
    made["tc_00"] = state("tc", 0, tc_wrong)
    row("tc", *made["tc_00"], 8277.0, 8561.0, True, "WRONG: torch.compile's start state with two planted changes (error_on_recompile = True; no clone on the way out)", 0)
    made["tc_01"] = state("tc", 1, tc_wrong, like=made["tc_00"][0])
    row("tc", *made["tc_01"], 8300.0, 8600.0, True, "the same tree as tc_00 once more", 90)

    for side in ("tc", "vm"):
        with open(f"{T}/{side}/deadline", "w") as f:
            f.write(f"{int(now) - 60}\n")
        shutil.copy2(f"{H}/llm/{side}/start_state.txt", f"{T}/{side}/start_state.txt")
    with open(f"{T}/start_time", "w") as f:
        f.write(f"{int(now) - 10860}\n")
    shutil.copy2(f"{H}/llm/eager.json", f"{T}/eager_after.json")
    if transcript:
        agent = os.path.basename(transcript)[len("agent-"):-len(".jsonl")]
        with open(f"{T}/agents.json", "w") as f:
            json.dump({"tc": agent, "vm": agent, "subagents_dir": os.path.dirname(transcript)}, f)
    print(f"mk_after_trial: {R}")
    for name, (path, sha) in made.items():
        print(f"  {name}: {path}")
    print(f"  the trial's cores: {open(f'{R}/cores.json').read()}")


if __name__ == "__main__":
    main()
