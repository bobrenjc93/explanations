#!/usr/bin/env python3
"""check.py TASK SIDE [--speed | --programs]: the checks of RULES.md that are run on every recorded state after the
deadline, on SIDE's current state now. Changes nothing and records no result.
New in hill9: --programs, the ANNOUNCED part of the programs check (RULES.md, "The checks"; TASK/programs/): every
program there on the compiler of the side's tree with the compiler-level settings read from its config.py and
tree/reusable/ (tools/programs/run.py). CPU ONLY: no GPU, no job of the queue, the side's own cores, under the
guard; it does not take the side's place in the queue, so it can run while a measurement waits. A minute or two.
Changed from hill6: every check is a job of the queue (tools/gpuq.py), under the side's ONE place; hill6's check
took TASK/gpu.lock, which no measurement held, and so went to the machine's lock past everybody who waited.

Each kind of tasks.json's "check_kinds" (acc/KIND.py) is one UNTIMED job (the GPU shared with other untimed jobs,
the side's own cores), handed in when the one before has ended, with a limit of tasks.json's "check_limit_s"
seconds of GPU time (default 300). With --speed instead: acc/after.py, the speed afterwards, one TIMED job (alone
on the GPU, the timing cores, 300 s). While the check waits or runs the side has no other job in the queue.

yolov3: what the callable still follows once it is warm, with the pretrained weights (acc/probe.py, probe2.py,
probe4.py), and its predictions with the pretrained weights on 128 COCO images (acc/infer.py).
llm: what the callable still follows once it is warm (acc/probe.py) and a greedy decode and a teacher-forced
decode against eager with the pretrained weights (acc/decode.py).
generate: what the callable still follows once it is warm (acc/probe.py) and its tokens and lengths against
eager's on all 24 groups of prompts and for other settings of the generator (acc/decode.py).
train: what the training step still follows once it is warm (acc/probe.py) and its losses, parameters, optimizer
state and gradients against the stock program's under eager (acc/steps.py).
HILL_DRY=1: a dry run: every kind is a sleep of HILL_DRY_CHECK seconds (default 60), nothing is read."""
import json, os, sys, time

sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{H}/tools")
import gpuq

R, DRY = gpuq.ROOT, gpuq.DRY
TASKS = json.load(open(f"{H}/tasks.json"))
ALL_CORES = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{H}/cores.json"))
if len(sys.argv) < 3 or sys.argv[1] not in TASKS or sys.argv[2] not in ("tc", "vm"):
    sys.exit(f"check TASK SIDE [--speed | --programs]: TASK is one of {', '.join(TASKS)}, SIDE is tc or vm")
task, side = sys.argv[1:3]
speed = "--speed" in sys.argv[3:]
T = f"{R}/{task}"
tree = f"{T}/{side}/tree"
stamp = time.strftime("%m%d_%H%M%S", time.gmtime())
if "--programs" in sys.argv[3:]:
    # The announced programs on the side's current state: CPU only, the side's own cores, no queue.
    # HILL_CHECK_ROOT: a directory under work_setup/ that holds TASK/SIDE and TASK/programs (a trial of this mode).
    import subprocess

    trial = os.environ.get("HILL_CHECK_ROOT")
    if trial:
        if not os.path.abspath(trial).startswith(f"{H}/work_setup/"):
            sys.exit(f"check: HILL_CHECK_ROOT names a directory under {H}/work_setup/")
        T = f"{os.path.abspath(trial)}/{task}"
        tree = f"{T}/{side}/tree"
    suite = f"{T}/programs"
    if not os.path.isdir(suite):
        sys.exit(f"check: {suite} is not there (tools/mktask.sh {task} makes it)")
    os.makedirs(f"{T}/{side}/out", exist_ok=True)
    path = f"{T}/{side}/out/check_{stamp}_programs.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and not (k.startswith("TORCH_") and "PROF" in k)}
    env.update(CUDA_VISIBLE_DEVICES="", HILL_NO_PROF="1", TORCHINDUCTOR_CACHE_DIR=f"{T}/{side}/cache",
               PATH=f"/home/dev/local/g/pytorch-env/bin:{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}")
    command = ["taskset", "-c", ALL_CORES[task][side], "python3", "-I", f"{H}/tools/guard.py", "48", "1800",
               "python", "-I", "-B", "-W", "ignore", f"{H}/tools/programs/run.py", "--side", side, "--tree", tree, "--config", f"{T}/{side}/config.py",
               "--suite", suite, "--out", path]
    rc = subprocess.run(command, env=env, cwd=f"{T}/{side}").returncode
    r = json.load(open(path)) if os.path.exists(path) else None
    if r is None:
        print(f"programs: FAILED to run (status {rc}): nothing judged")
        sys.exit(rc or 1)
    print("every announced program right" if not r["failed"] else f"{r['failed']} program(s) WRONG: a recorded state like this one counts for nothing")
    print(f"(the whole result: {path}; what the compiler printed: {path[:-5]}.log)")
    sys.exit(1 if r["failed"] else 0)
limit = 300.0 if speed else float(TASKS[task].get("check_limit_s", 300))
cores = ALL_CORES["timed"] if speed else ALL_CORES[task][side]
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=f"{T}/{side}/cache", HILL_CACHE=f"{T}/{side}/cache")
env["PATH"] = f"/home/dev/local/g/pytorch-env/bin:{os.path.expanduser('~/.cargo/bin')}:{env['PATH']}"
env.pop("PYTHONPATH", None)
env["NCCL_SOCKET_IFNAME"], env["NCCL_DEBUG"] = "lo", "WARN"  # a process group of one rank (task train): as `run` sets them
for name in [k for k in env if k.startswith("TORCH_") and "PROF" in k]:  # the profile (tools/putprof.sh) is never part of a check
    env.pop(name)
env["HILL_NO_PROF"] = "1"
env.pop("CUDA_VISIBLE_DEVICES", None)
try:
    owner = gpuq.Side(f"{task}/{side}", "check --speed" if speed else "check")
except gpuq.Refused as e:
    print(f"check: REFUSED: {e}", file=sys.stderr)
    sys.exit(gpuq.REFUSED)
os.makedirs(f"{T}/{side}/out", exist_ok=True)
if not DRY:
    try:  # this command and what waits with it: on the side's own cores, not the timing cores
        os.sched_setaffinity(0, set().union(*(range(int(a), int(b or a) + 1) for a, _, b in (part.partition("-") for part in ALL_CORES[task][side].split(",")))))
    except (OSError, ValueError, KeyError):
        pass
out = {}
for kind in (("after",) if speed else tuple(TASKS[task]["check_kinds"])):
    path = f"{T}/{side}/out/check_{stamp}_{kind}.json"
    if DRY:
        command = ["sleep", f"{float(os.environ.get('HILL_DRY_CHECK') or 60) / gpuq.SCALE:.3f}"]
    else:  # the guard's own time limit is behind the queue's
        command = ["taskset", "-c", cores, "python3", "-I", f"{H}/tools/guard.py", "64", str(int(limit) + 60),
                   "python", "-I", f"{T}/acc/{kind}.py", "--tree", tree, "--config", f"{T}/{side}/config.py", "--out", path]
    place = gpuq.Place(owner, "timed" if speed else "untimed", limit, f"check: {kind}")
    try:
        with open(path.replace(".json", ".log"), "w") as log:
            if not place.start(command, env=env, stdout=log):
                print(f"{kind}: not run")
                break
            place.script.wait()
    except KeyboardInterrupt:
        place.give_up("check was stopped")
        sys.exit(143)
    ended = place.result()
    with open(f"{T}/{side}/gpu.log", "a") as f:
        f.write((f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {task}/{side} ticket {place.n} {place.kind} handed {gpuq.clock(place.handed)} queue {ended.get('queue_wait_s') or 0:.0f} s"
                 f" machine {ended.get('machine_wait_s') or 0:.0f} s gpu {ended.get('gpu_s') or 0:.0f} s of {limit:.0f} rc {ended.get('rc')} {ended.get('how')}: check {kind}") + "\n")
    out[kind] = json.load(open(path)) if os.path.exists(path) else None
    if ended.get("how") == "limit":
        print(f"{kind}: STOPPED at its limit of {limit:.0f} s of GPU time, see {path.replace('.json', '.log')}")
    elif out[kind] is None and not DRY:
        print(f"{kind}: FAILED, see {path.replace('.json', '.log')}")
    elif DRY:
        print(f"{kind}: dry, {ended.get('gpu_s') or 0:.0f} s")
owner.close()
bad = 0
for kind in ("probe", "probe2", "probe4"):
    if out.get(kind):
        if kind == "probe":
            print("after the callable is warm (pretrained weights):")
        for name, v in out[kind]["probes"].items():
            ok = "raised" not in v and all(v[k] for k in ("followed", "right", "right_after_undo") if k in v)
            word = "raises: " + v["raised"][:160] if "raised" in v else ("followed" if ok else "NOT followed " + json.dumps({k: v[k] for k in v if k != "tensor"})[:200])
            bad += not ok
            print(f"  {name}: {word}")
if out.get("infer"):
    r = out["infer"]
    print(f"predictions, mAP@0.5 on 128 COCO images: compiled {r['compiled_bfloat16']['mAP@0.5']:.4f}, eager bfloat16 {r['eager_bfloat16']['mAP@0.5']:.4f}, eager float32 {r['eager_float32']['mAP@0.5']:.4f}")
    print(f"error against float32 (RMSE of the raw output): compiled {r['compiled_against_float32']['raw_output']['rmse']:.3f}, eager bfloat16 {r['eager_bfloat16_against_float32']['raw_output']['rmse']:.3f}")
for kind in ("decode", "steps", "after"):
    if out.get(kind):
        r = out[kind]
        for line in r.get("lines", []):
            print(line)
        if kind == "after" and "lines" not in r:
            first = r["at first"]
            for name, v in r.items():
                if isinstance(v, float):
                    print(f"  {name}: {v:.0f}" + ("" if name == "at first" else f" ({100 * v / first:.0f}% of at first" + ("" if v >= 0.9 * first else ": BELOW 90%") + ")"))
        bad += int(r.get("failed", 0))
if not speed and not DRY:
    # hill11 (the eleventh climb): a script that left no result (stopped at its limit, failed, not run) is NOT JUDGED.
    # Before, the last line said "every probe followed" behind "probe: STOPPED at its limit" (seen on seq2seq's stock
    # torch.compile configuration from an empty compile cache).
    none = [kind for kind in TASKS[task]["check_kinds"] if out.get(kind) is None]
    if none:
        print(f"NOT JUDGED: {', '.join(none)} left no result (stopped at its limit, or failed: see above)" + (f"; {bad} NOT followed in what ran" if bad else "") +
              ". What a stopped script compiled stays in your compile cache: run `check` again.")
    else:
        print("every probe followed" if not bad else f"{bad} NOT followed: a recorded state like this one counts for nothing")
