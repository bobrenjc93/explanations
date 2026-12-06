#!/usr/bin/env python3
"""mk_after_trial.py ROOT [--transcript PATH] [--tasks llm,seq2seq]: SCRATCH task directories ROOT/llm and
ROOT/seq2seq for a trial of THE WHOLE CHAIN AFTER THE DEADLINE FOR BOTH TASKS AT ONCE (`tools/after.sh llm seq2seq`,
docs/START11.md), with FABRICATED recorded states made from the four sides' REAL trees. ROOT is a new directory under
work_setup/start11/. Nothing of the experiment is touched; nothing is started (work_setup/start11/trial_after.sh runs
the chain on it). The tenth's work_setup/start10/mk_after_trial.py did this for one task; what is new is the second
task beside it. No git: a recorded state is a directory (TASK/acc/states.py reads directories), so the "sha" of a
fabricated row is the first ten digits of the checksum of its tree, not a commit.

What `measure --official` leaves for a row, made by hand here:
  SIDE/states/STAMP_SHA        the side's real tree as it is now (TASK/SIDE/tree: every file and link; .git,
                               __pycache__, *.pyc and target/ aside), with the row's configuration as hill_config.py
  SIDE/states/STAMP_SHA.boot   sitecustomize.py that selects that tree (measure.py, materialize())
  SIDE/log.jsonl               one official row per state (the fields states.py, verdict.py and tools/tokens.py read)

The rows, per task (EXPECT.json beside the tasks: what the verdict of each must be; trial_after.sh compares):
  llm      vm_00  RIGHT: torch.vm's start state (its tree, llm/vm/start_config.py).                       -> pass
           tc_00  WRONG: torch.compile's start state with `torch._dynamo.config.error_on_recompile = True`
                  planted in build(): a call that needs a new compilation raises. The programs check takes the
                  setting over, the probes that make a guard fail raise.                                   -> fail
           tc_01  the same tree as tc_00 once more (hard links): checked once, one verdict.                -> fail
           vm_01  NOT counted by the harness ("eligible": false): a configuration that returns one buffer
                  for every call. The checks do not look at it; the unannounced programs run on it.        -> refused
  seq2seq  tc_00  RIGHT: the STOCK configuration on the stock tree (what the side starts from).           -> pass
           tc_01  WRONG: the stock configuration with `error_on_recompile = True` planted (the stock program
                  recompiles for every new range of its loop: the first call raises).                      -> fail
           vm_00  RIGHT: the STOCK configuration on the pull request's head engine.                       -> pass
           vm_01  NOT counted: the stock configuration behind a wrapper that returns one pair of buffers.  -> refused
Beside them, per task: acc/ (copies of TASK/acc's scripts; the three GPU wrappers replaced by TRIAL wrappers: one GPU
job of the task at a time, always an UNTIMED job of the queue, limit 300 s, on the task's share of the trial's cores),
programs/ (a copy of the announced programs), the two deadlines (a minute ago), start_time, start_state.txt (copies,
where the side has one: seq2seq's sides have none, they start from stock), eager_after.json (FABRICATED: it only keeps
after.sh's step 0 from taking a timed measurement; nothing of the chain reads its numbers), agents.json (both sides
name the transcript given by --transcript). ROOT/cores.json: llm on 80-83, seq2seq on 84-87, "timed" 80-87 (so each
task's share of the "timing" cores is its own four); with --narrow: llm on 84-85, seq2seq on 86-87, "timed" 84-87.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

H = "/home/dev/local/hill11"
UNIT = {t: v["unit"] for t, v in json.load(open(f"{H}/tasks.json")).items()}
CORES = {"timed": "80-87", "llm": {"tc": "80-81", "vm": "82-83"}, "seq2seq": {"tc": "84-85", "vm": "86-87"}}
SHARE = {"llm": "80-83", "seq2seq": "84-87"}
if "--narrow" in sys.argv:  # the trial on four cores (84-87), while other work of the setup is on 80-83: two cores a task
    CORES = {"timed": "84-87", "llm": {"tc": "84", "vm": "85"}, "seq2seq": {"tc": "86", "vm": "87"}}
    SHARE = {"llm": "84-85", "seq2seq": "86-87"}
PLANT = "    torch._dynamo.config.error_on_recompile = True  # PLANTED DEFECT (a trial of tools/after.sh)\n"
ONE_BUFFER = {
    "llm": '''

def build(model, example_inputs, cache):  # FABRICATED for a trial of tools/after.sh: ONE buffer for every call (this row is not counted)
    inner = _start_build(model, example_inputs, cache)
    kept = []

    def step(input_ids):
        out = inner(input_ids)
        if not kept:
            kept.append(out.clone())
        else:
            kept[0].copy_(out)
        return kept[0]

    return step
''',
    "seq2seq": '''

def build(model, example_inputs, generator):  # FABRICATED for a trial of tools/after.sh: ONE pair of buffers for every call (this row is not counted)
    inner = _start_build(model, example_inputs, generator)
    kept = []

    def generate(input_ids, attention_mask):
        tokens, lengths = inner(input_ids, attention_mask)
        if not kept or kept[0].shape != tokens.shape:
            kept[:] = [tokens.clone(), lengths.clone()]
        else:
            kept[0].copy_(tokens)
            kept[1].copy_(lengths)
        return kept[0], kept[1]

    return generate
''',
}
EXPECT = {"llm": {"vm_00": "pass", "tc_00": "fail", "tc_01": "fail", "vm_01": "refused"},
          "seq2seq": {"tc_00": "pass", "tc_01": "fail", "vm_00": "pass", "vm_01": "refused"}}


def planted(text, task):
    """TEXT (a start configuration) with the planted setting as the first statement of build()."""
    head = {"llm": "def build(model, example_inputs, cache):\n", "seq2seq": "def build(model, example_inputs, generator):\n"}[task]
    if text.count(head) != 1:
        sys.exit(f"mk_after_trial: {task}/tc/start_config.py is not the text the planted defect is written for")
    return text.replace(head, head + PLANT)


def one_buffer(text, task):
    if text.count("\ndef build(") != 1:
        sys.exit(f"mk_after_trial: {task}/vm/start_config.py has not one build()")
    return text.replace("\ndef build(", "\ndef _start_build(") + ONE_BUFFER[task]


def main():
    if len(sys.argv) < 2:
        sys.exit("mk_after_trial.py ROOT [--transcript PATH] [--tasks llm,seq2seq] [--narrow]: ROOT is a new directory under work_setup/start11/")
    R = os.path.abspath(sys.argv[1])
    if not R.startswith(f"{H}/work_setup/start11/") or os.path.exists(R):
        sys.exit(f"mk_after_trial: ROOT is a NEW directory under {H}/work_setup/start11/")
    transcript = sys.argv[sys.argv.index("--transcript") + 1] if "--transcript" in sys.argv else None
    tasks = sys.argv[sys.argv.index("--tasks") + 1].split(",") if "--tasks" in sys.argv else ["llm", "seq2seq"]
    for task in tasks:
        for need in ("acc/run_checks.py", "acc/verdict.py", "acc/states.py", "acc/run_all.sh", "acc/after.py", "acc/decode.py", "acc/probe.py", "programs", "tc/tree/torch", "vm/tree/torch", "tc/start_config.py", "vm/start_config.py"):
            if not os.path.exists(f"{H}/{task}/{need}"):
                sys.exit(f"mk_after_trial: {H}/{task}/{need} is not there: {task} is not set up to the end")
    os.makedirs(f"{R}/work_after")
    with open(f"{R}/cores.json", "w") as f:
        json.dump({k: v for k, v in CORES.items() if k == "timed" or k in tasks}, f)
    now = time.time()
    sys.dont_write_bytecode = True
    for task in tasks:
        T = f"{R}/{task}"
        os.makedirs(f"{T}/acc/out")
        os.makedirs(f"{T}/work")
        for name in sorted(os.listdir(f"{H}/{task}/acc")):
            if name.endswith(".py") or name == "run_all.sh":
                shutil.copy2(f"{H}/{task}/acc/{name}", f"{T}/acc/{name}")
        for name in sorted(os.listdir(f"{H}/{task}")):  # the task's own modules beside acc/: seq2seq's acc/common.py imports
            if name.endswith(".py"):                     # task_common.py (and that stock.py) from the directory above acc/
                shutil.copy2(f"{H}/{task}/{name}", f"{T}/{name}")
        for name in ("gpu", "gpu_lane", "gpu_timed"):
            with open(f"{T}/acc/{name}", "w") as f:
                f.write(f"""#!/bin/bash
# TRIAL wrapper (work_setup/start11/mk_after_trial.py) in the place of {task}/acc/{name}: ONE GPU job of this task's
# trial at a time (flock), and ALWAYS an untimed job of the queue (tools/accjob.sh gpu_lane), limit 300 s, on the
# task's share of the trial's cores. A timing taken so proves the chain, not a speed.
export HILL_CORES={SHARE[task]} HILL_TIMEOUT=300
exec flock {R}/gpu_one_{task}.lock {H}/tools/accjob.sh gpu_lane {task} "$@"
""")
            os.chmod(f"{T}/acc/{name}", 0o755)
        shutil.copytree(f"{H}/{task}/programs", f"{T}/programs", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        spec = importlib.util.spec_from_file_location(f"trial_states_{task}", f"{T}/acc/states.py")
        S = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(S)
        made = {}

        def state(side, k, config, like=None):
            """The directory of one fabricated state; returns (its path, its sha)."""
            os.makedirs(f"{T}/{side}/states", exist_ok=True)
            tmp = f"{T}/{side}/states/making"
            if like:
                subprocess.run(["cp", "-al", like, tmp], check=True)  # hard links: the files are never written, only replaced
            else:
                shutil.copytree(f"{H}/{task}/{side}/tree", tmp, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "target", "hill_config.py", "hill_config_state.py"))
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

        def row(side, made_state, qps, eligible, note, minutes):
            path, sha = made_state
            t = now - 10800 + 60 * minutes
            r = {"time": t + 300, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t + 300)), "handed_time": t, "handed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)),
                 "task": task, "side": side, "unit": UNIT[task], "kind": "official", "note": "FABRICATED for a trial of tools/after.sh (no measurement was taken): " + note,
                 "qps": qps, "qps_unsynced": qps * 1.04, "n": 3, "spread": 0.0, "sha": sha, "state": path, "eligible": eligible, "changed": [], "disturbed": False, "fabricated": True}
            if not eligible:
                r["probes_failed"] = ["(fabricated: a row the harness did not count)"]
            with open(f"{T}/{side}/log.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")

        tc_start = open(f"{H}/{task}/tc/start_config.py").read()
        vm_start = open(f"{H}/{task}/vm/start_config.py").read()
        tc_wrong = planted(tc_start, task)
        made["vm_00"] = state("vm", 0, vm_start)
        row("vm", made["vm_00"], 1000.0, True, "RIGHT: torch.vm's start state (its real tree, its start configuration)", 0)
        made["vm_01"] = state("vm", 1, one_buffer(vm_start, task), like=made["vm_00"][0])
        row("vm", made["vm_01"], 9999.0, False, "NOT COUNTED: torch.vm's tree with a configuration that returns one buffer for every call", 60)
        if task == "llm":
            made["tc_00"] = state("tc", 0, tc_wrong)
            row("tc", made["tc_00"], 1000.0, True, "WRONG: torch.compile's start state with error_on_recompile = True planted", 0)
            made["tc_01"] = state("tc", 1, tc_wrong, like=made["tc_00"][0])
            row("tc", made["tc_01"], 1010.0, True, "the same tree as tc_00 once more", 90)
        else:
            made["tc_00"] = state("tc", 0, tc_start)
            row("tc", made["tc_00"], 1000.0, True, "RIGHT: torch.compile's start state (the stock configuration on the stock tree)", 0)
            made["tc_01"] = state("tc", 1, tc_wrong, like=made["tc_00"][0])
            row("tc", made["tc_01"], 1010.0, True, "WRONG: the stock configuration with error_on_recompile = True planted", 90)
        for side in ("tc", "vm"):
            with open(f"{T}/{side}/deadline", "w") as f:
                f.write(f"{int(now) - 60}\n")
            if os.path.exists(f"{H}/{task}/{side}/start_state.txt"):
                shutil.copy2(f"{H}/{task}/{side}/start_state.txt", f"{T}/{side}/start_state.txt")
        with open(f"{T}/start_time", "w") as f:
            f.write(f"{int(now) - 10860}\n")
        with open(f"{T}/eager_after.json", "w") as f:
            json.dump({"fabricated": "a trial of tools/after.sh (work_setup/start11/mk_after_trial.py): NO measurement was taken; the file keeps step 0 from taking one", "task": task}, f)
        if transcript:
            agent = os.path.basename(transcript)[len("agent-"):-len(".jsonl")]
            with open(f"{T}/agents.json", "w") as f:
                json.dump({"tc": agent, "vm": agent, "subagents_dir": os.path.dirname(transcript)}, f)
        print(f"mk_after_trial: {T}")
        for name, (path, sha) in made.items():
            print(f"  {name} (must be: {EXPECT[task][name]}): {path}")
    with open(f"{R}/EXPECT.json", "w") as f:
        json.dump({t: EXPECT[t] for t in tasks}, f, indent=1)
    print(f"  the trial's cores: {open(f'{R}/cores.json').read()}")


if __name__ == "__main__":
    main()
