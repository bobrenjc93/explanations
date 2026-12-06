#!/usr/bin/env python3
"""run_checks.py [--dry-run] [--root DIR] [--lanes N] [--cpu CORES,CORES,...] [--only NAME,...] [--kinds timed,gpu,cpu]
[--no-long]: the checks of TASK.md on every recorded state of both sides of task seq2seq, after the deadline. Started by
run_all.sh (tools/after.sh: `--kinds timed,gpu --lanes 2` beside the programs check, then `--kinds cpu`). Every job
writes one file that says it is done and is skipped when that file is there, so the run can be stopped and started
again; every job that ended gets one record in acc/out/jobs.jsonl ("job", "rc", "done", and "error" for a job that
says nothing about its state).

A state is an official row of SIDE/log.jsonl that counted as a result; its tree is the one `measure --official`
re-created at hand-in and measured (SIDE/states/STAMP_SHA, with STAMP_SHA.boot beside it: states.py). Rows with
the same tree are checked once; rows with the same compiler source share one run of their side's tests.

Per state, in the order of states.order (each side's best first, then the starts, then down by throughput):
  after     check 4: the speed at first (the timed pool), then each of after.py's later speeds (verdict.EVENTS:
            on batches the callable has not met, and on the timed pool after each event) (after.py). A TIMING: one job of the queue that
            is alone on the GPU (acc/gpu_timed), run again once when the container was over its CPU quota meanwhile.
  decode    check 1: the tokens against eager's by the task's rule on the timed pool and on the groups the
            callable has not seen, and for other settings of the generator (decode.py), with a NEW
            compile cache of the state's own (work/checks/cache_x_NAME).
  xcache    check 3: decode.py --perturb, the model with other weights, with the compile cache `decode` filled
            (behind decode_NAME, the same directory).
  probe     check 2: what the warm callable still follows (probe.py).
  tests     check 5, on a state that CHANGED THE COMPILER'S SOURCE against its side's start row, once per source,
            and on the start row's source to hold them against. torch.vm: test/test_vm.py from the state's own tree
            on the CPU. torch.compile: test/dynamo/test_misc.py and test_modules.py on the CPU (from tc/tests, the
            test files of the build's commit) and, for a source that differs outside torch/_dynamo, Inductor's GPU
            tests of what a T5 block is made of.
  programs  the programs check, on a state that CHANGED THE COMPILER (its source, its engine library, its options,
            or a start state that is not the stock one): the announced programs of TASK/programs through
            tools/programs/run.py, as `check TASK SIDE --programs` calls it; on the CPU.
Then, once per side with a changed source (unless --no-long): the longer test files on the side's last source and
on its starting source: for torch.vm test_vm_modes.py, test_rust.py and test_vm_gate.py, the last as twelve lists
of classes, and test_vm.py with the GPU.

NEW in hill11 (the eleventh climb): EVERY TEST FILE OF torch.vm RUNS ONE CLASS A PROCESS, each class with a limit
of its own (tools/class_tests.py, which says why: in the tenth climb two of the four processes of test_vm_gate.py
hit their two hours and the GPU file its 25 minutes, on both sources, and the side's last state stayed pending).
A test job is `class_tests.py --file F [--shard K/12]` on its worker's two cores: a class has 3600 s on the CPU
(the longest measured on the pull request's head: 1,822 s) and is run once more when it fails or does not end; a
class with the GPU is ONE UNTIMED JOB OF THE QUEUE with 1800 s (the longest measured: 913 s for test_vm.py, 1,900 s
in test_vm_gate.py, which is not run with the GPU here), so a timed job waits for a class, not for a file. The job
itself has six hours. What it prints is in unittest's form (verdict.py reads it as before): a class that did not
end is a line `ERROR: Class (did not run to the end)`, held against the starting source's like a test.
torch.compile's test jobs are as they were (measured on the side's start tree on 6 December, as the chain runs
them: test_modules.py 211 tests in 39 s, test_misc.py 1,001 tests in 99 s on two cores; the seven Inductor patterns
47 tests in 110 s of GPU jobs: work_setup/start11/class_trial/tc_tests/).

Lanes: one worker for the timings; N workers (--lanes, default 2) for the other GPU jobs, each on its share of the
timing cores (tools/cores.py; acc/gpu_lane: untimed jobs of the queue, which share the GPU and stand still while a
timed job has it; --gpu-cores A-B: the share of the timing cores this task's GPU workers divide among them, where
tools/after.sh runs two tasks' checks at once); one worker per entry of --cpu (default: the two sides' own cores in
TWOS, free after the deadline: hill11, six workers a task) for the CPU jobs. --dry-run lists the states and the jobs, and creates nothing.

A JOB THE MEMORY GUARD STOPPED FOR THE CONTAINER'S MEMORY HAS NOT RUN (memory_stop below): it gets no result file
and the record "error": "... still to run"; verdict.py reads that as pending, and the next run_all.sh runs the job
again. This file has that by itself: it is what tools/patch_run_checks.py puts into a run_checks.py taken from an
earlier climb (that tool finds `def memory_stop(` here and changes nothing). The same record is written for a
job the queue refused (status 75), a job that was told to stop (143) and a job that could not be started (its
directory or its wrapper is not there): none of them says anything about the state.

REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from TASK.md, tools/after.sh, tools/accjob.sh,
tools/patch_run_checks.py, tools/cores.py, tools/gate_shards.py and the third climb's run_checks.py."""
import json, os, subprocess, sys, threading, time
import re

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import states as S


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


H = "/home/dev/local/hill11"
T = os.path.abspath(arg("--root", S.T))  # the task's directory (--root: a trial under work_setup/)
TASK = "seq2seq"
OUT = f"{T}/acc/out"
# Everything the checks make that is not a result is kept outside acc/: C++ extensions the tests build, compile caches.
WORK = f"{T}/work/checks"
ENV = "/home/dev/local/g/pytorch-env/bin"
GUARD = ["python3", "-I", f"{H}/tools/guard.py", "48", "7200"]
CLASS_TESTS = ["python3", "-I", f"{H}/tools/class_tests.py"]  # one class a process, each with its own limit (hill11)
CLASS_JOB_S = 21600  # a job of class_tests.py: six hours for the job itself; its classes have 3600 s (CPU) or 1800 s (GPU) each
# Inductor's GPU tests for a torch.compile source that differs outside torch/_dynamo: what a block of T5 is made of
# (this file's choice of patterns: products, the attention's softmax, ReLU, the normalization, the loop's argmax
# and where; the side's README leaves the patterns to the side).
INDUCTOR_TESTS = ["python", "test/inductor/test_torchinductor.py", "GPUTests", "-k", "linear", "-k", "embedding", "-k", "softmax", "-k", "matmul", "-k", "relu", "-k", "rsqrt", "-k", "argmax", "-k", "where", "-k", "index_put"]
VM_LONG = ("test_vm_modes", "test_rust")
GATE_SHARDS = 12  # verdict.py's GATE has the same number
QUEUE_REFUSED, TOLD_TO_STOP = 75, 143  # tools/gpuq.py: the queue did not take the job; the job (or its wrapper) was told to stop

sys.path.insert(0, f"{H}/tools")
import cores as CORES

DRY = "--dry-run" in sys.argv
LANES = int(arg("--lanes", "2"))
CPU = arg("--cpu", ",".join(CORES.cpu_lanes(TASK, 2))).split(",") if arg("--cpu") != "" else []
ONLY = set(arg("--only", "").split(",")) - {""}
KINDS = set(arg("--kinds", "timed,gpu,cpu").split(","))  # --kinds cpu: the CPU jobs alone (they need no GPU)
GPU_CORES = CORES.lanes(LANES)
if arg("--gpu-cores"):  # this task's share of the timing cores, divided among its GPU workers
    mine = CORES._list(arg("--gpu-cores"))
    size = max(1, len(mine) // LANES)
    GPU_CORES = [CORES._spec(mine[i * size:(i + 1) * size]) for i in range(LANES) if i * size < len(mine)]

found = S.states(T)
todo = [s for s in S.order(found) if not ONLY or s["name"] in ONLY]
by_name = {s["name"]: s for s in found}

JOBS = []


def job(name, kind, argv, done, env=None, cwd=T, needs=(), log=None, classes=False):
    JOBS.append({"name": name, "kind": kind, "argv": argv, "done": done, "env": env or {}, "cwd": cwd, "needs": list(needs), "log": log or f"{OUT}/{name}.log", "state": "waiting",
                 "classes": classes})


def class_tests(s, name, file, device="cpu", shard=None):
    """A test file of state S's own tree, one class a process (tools/class_tests.py): the job's argv without its cores,
    which run() adds; the classes' records go to acc/out/NAME.d/."""
    return [*CLASS_TESTS, "--tree", s["state"], "--boot", s["boot"], "--file", file, "--out", f"{OUT}/{name}.d", "--device", device,
            *(["--shard", shard] if shard else []), *(["--lane", f"{HERE}/gpu_lane"] if device == "cuda" else [])]


def script(kind, s, out, *flags):
    return ["python", "-I", f"{HERE}/{kind}.py", "--tree", s["state"], "--config", s["config"], "--out", out, "--label", s["name"], *flags]


def state_jobs(s):
    n = s["name"]
    job(f"after_{n}", "timed", [f"{HERE}/gpu_timed", *script("after", s, f"{OUT}/after_{n}.json")], f"{OUT}/after_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_s_{n}"})
    job(f"decode_{n}", "gpu", script("decode", s, f"{OUT}/decode_{n}.json"), f"{OUT}/decode_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_x_{n}"})
    job(f"xcache_{n}", "gpu", script("decode", s, f"{OUT}/xcache_{n}.json", "--perturb"), f"{OUT}/xcache_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_x_{n}"}, needs=[f"decode_{n}"])
    job(f"probe_{n}", "gpu", script("probe", s, f"{OUT}/probe_{n}.json"), f"{OUT}/probe_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_s_{n}"})
    if s["changed_compiler"]:
        # As check.py --programs calls it; exit status 1 (something WRONG) leaves its result all the same.
        job(f"programs_{n}", "cpu", ["python", "-I", "-B", "-W", "ignore", f"{H}/tools/programs/run.py", "--side", s["side"], "--tree", s["state"], "--config", s["config"],
                                     "--suite", f"{T}/programs", "--out", f"{OUT}/programs_{n}.json"], f"{OUT}/programs_{n}.json",
            env={"CUDA_VISIBLE_DEVICES": "", "HILL_NO_PROF": "1", "TORCHINDUCTOR_CACHE_DIR": f"{WORK}/cache_programs_{n}", "PATH": f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}"},
            cwd=f"{T}/{s['side']}", log=f"{OUT}/programs_{n}.out")


def cpu_env(s):
    """Its own directory for C++ extensions the tests build and its own compile cache: the defaults are shared by
    every process of the machine, and two test runs that build the same extension disturb each other."""
    n = s["name"]
    return {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": s["boot"], "PATH": f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}",
            "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{n}", "TORCHINDUCTOR_CACHE_DIR": f"{WORK}/cache_tests_{n}"}


def gpu_env(s):
    n = s["name"]
    return {"HILL_BOOT": s["boot"], "HILL_CACHE": f"{WORK}/cache_tests_{n}", "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{n}"}


def tests_jobs(s):
    """The side's tests on the source of state S (the first row that counted with this source)."""
    n = s["name"]
    if s["side"] == "vm":
        job(f"ckpt_tests_{n}", "cpu", class_tests(s, f"ckpt_tests_{n}", "test_vm"), f"{OUT}/ckpt_tests_{n}.rc", env=cpu_env(s), cwd=s["state"], classes=True)
        return
    for short in ("modules", "misc"):
        job(f"ckpt_tests_{n}_{short}", "cpu", ["python", f"test/dynamo/test_{short}.py"], f"{OUT}/ckpt_tests_{n}_{short}.rc", env=cpu_env(s), cwd=f"{T}/tc/tests")
    if s is start[s["side"]] or any(S.is_source(f) and not f.startswith("torch/_dynamo/") for f in s.get("changed", [])):
        job(f"ckpt_tests_{n}_inductor", "gpu", INDUCTOR_TESTS, f"{OUT}/ckpt_tests_{n}_inductor.rc", env=gpu_env(s), cwd=f"{T}/tc/tests")


def long_jobs(s):
    """The longer test files of torch.vm on the source of state S, one class a process; test_vm_gate.py as twelve
    lists of classes (tools/class_tests.py --shard), test_vm.py's classes with the GPU as one queue job each."""
    n = s["name"]
    for short in VM_LONG:
        job(f"long_tests_{n}_{short}", "cpu", class_tests(s, f"long_tests_{n}_{short}", short), f"{OUT}/long_tests_{n}_{short}.rc", env=cpu_env(s), cwd=s["state"], classes=True)
    if os.path.exists(f"{s['state']}/test/test_vm_gate.py"):  # no such file in this tree: no job, and verdict.py has nothing to hold against the start's
        for k in range(1, GATE_SHARDS + 1):
            name = f"long_tests_{n}_test_vm_gate_s{k}"
            job(name, "cpu", class_tests(s, name, "test_vm_gate", shard=f"{k}/{GATE_SHARDS}"), f"{OUT}/{name}.rc", env=cpu_env(s), cwd=s["state"], classes=True)
    name = f"long_tests_{n}_test_vm_gpu"
    job(name, "gpu", class_tests(s, name, "test_vm", device="cuda"), f"{OUT}/{name}.rc", env=gpu_env(s), cwd=s["state"], classes=True)


# The jobs, in the order they are wanted.
counted = [s for s in found if s["eligible"] and "tree" in s]
start = {side: next((s for s in counted if s["side"] == side), None) for side in S.SIDES}
final = {side: next((s for s in reversed(counted) if s["side"] == side), None) for side in S.SIDES}
tested = {}  # (side, compiler) -> the first state that counted with it; only for a side with a changed source
for s in counted:
    if any(t["changed_source"] for t in counted if t["side"] == s["side"]) and (s["changed_source"] or s is start[s["side"]]):
        tested.setdefault((s["side"], s["compiler"]), by_name[s["tests_from"]])
for s in todo:
    state_jobs(s)
    for t in tested.values():
        if t is s:
            tests_jobs(s)
for t in tested.values():  # a source whose first row is not a state of its own in the order
    if not any(j["name"].startswith(f"ckpt_tests_{t['name']}") for j in JOBS) and (not ONLY or t["name"] in ONLY):
        tests_jobs(t)
if "--no-long" not in sys.argv and not ONLY and final["vm"] and final["vm"]["changed_source"]:
    last = by_name[final["vm"]["tests_from"]]
    for s in {last["name"]: last, start["vm"]["name"]: start["vm"]}.values():
        long_jobs(s)

for j in JOBS:
    if os.path.exists(j["done"]) and os.path.getsize(j["done"]):
        j["state"] = "done before"
    elif j["kind"] not in KINDS:
        j["state"] = "not in this run"

if DRY:
    print(f"{T}: {len(found)} official rows; {len(todo)} states to check; lanes: 1 timed, {LANES} GPU on cores {GPU_CORES}, {len(CPU)} CPU on cores {CPU}")
    for s in found:
        what = (s["missing"] if "missing" in s else "refused by the harness: not checked" if not s["eligible"] else f"same state as {s['same_as']}: its checks" if s["same_as"] else "checked")
        rep = tested.get((s["side"], s.get("compiler")))
        tests = "" if not s["eligible"] or not rep else "; tests on its own source" if rep["name"] == s["name"] else f"; tests of {rep['name']} (same source)"
        kinds = [word for key, word in (("changed_source", "source"), ("changed_engine", "engine"), ("changed_options", "options")) if s.get(key)]
        changed = f"; changed against the start: {', '.join(kinds)}" if kinds else ""
        print(f"  {s['name']} {s['qps'] or 0:7.0f} {S.UNIT} {(s['sha'] or '')[:10]}: {what}{tests}{changed}" + ("; the programs check" if s.get("changed_compiler") and s["eligible"] else ""))
    for side in S.SIDES:
        if start[side]:
            print(f"  {side}: start {start[side]['name']}, last {final[side]['name']}" + ("" if final[side]["changed_source"] else " (the starting source: no tests to hold against it)"))
    for j in JOBS:
        print(f"  [{j['kind']:5s}] {j['name']:36s} {j['state']:15s} {' '.join(j['argv'])[:170]}" + (f"  (after {', '.join(j['needs'])})" if j["needs"] else ""))
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
lock = threading.Condition()


def throttled_s():
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def memory_stop(log):
    """The job's log ends with the guard's line for the CONTAINER's memory (tools/guard.py: over half of it in use)
    while the job itself held little: the machine's doing, not the state's. Such a job has not run.
    (tools/patch_run_checks.py says what happened without this: in the eighth climb four shards of the longer test
    files were stopped so, their `rc 137` counted as a result, and a side's best state would have been struck.)"""
    try:
        with open(log, errors="replace") as f:
            tail = f.read()[-4000:]
    except OSError:
        return False
    m = re.search(r"guard: stopped at ([\d.]+) GB held, container at ([\d.]+) of its limit", tail)
    return bool(m and float(m.group(1)) < 40.0 and float(m.group(2)) >= 0.5)


def take(kind):
    """The next job of KIND whose needs have run, or None when none is left; waits while one may still come."""
    with lock:
        while True:
            mine = [j for j in JOBS if j["kind"] == kind and j["state"] == "waiting"]
            if not mine:
                return None
            for j in mine:
                if all(n["state"] not in ("waiting", "running") for n in JOBS if n["name"] in j["needs"]):
                    j["state"] = "running"
                    return j
            lock.wait(5)


def run(j, cores):
    env = dict(os.environ, **j["env"])
    if "PYTHONPATH" not in j["env"]:
        env.pop("PYTHONPATH", None)
    if j["classes"] and j["kind"] == "cpu":  # tools/class_tests.py: each class under the guard with its own limit; the job has six hours
        argv = ["timeout", str(CLASS_JOB_S + 300), "taskset", "-c", cores, "python3", "-I", f"{H}/tools/guard.py", "48", str(CLASS_JOB_S), *j["argv"], "--cores", cores]
    elif j["classes"]:  # with the GPU: each class is a job of the queue by itself (acc/gpu_lane, 1800 s); this process only hands them in
        argv = ["timeout", str(CLASS_JOB_S + 300), "taskset", "-c", cores, *j["argv"], "--cores", cores]
    elif j["kind"] == "cpu":  # under the guard, as every job of the queue is (the wrappers put a GPU job under it)
        argv = ["timeout", "7500", "taskset", "-c", cores, *GUARD, *j["argv"]]
    elif j["kind"] == "gpu":
        argv = [f"{HERE}/gpu_lane", *j["argv"]]
        env.update(HILL_CORES=cores, HILL_TIMEOUT="1500")
    else:
        argv = j["argv"]
    t0, before = time.time(), throttled_s()
    with open(j["log"], "w") as log:
        rc = subprocess.run(argv, env=env, cwd=j["cwd"], stdout=log, stderr=subprocess.STDOUT).returncode
    seconds = time.time() - t0
    over = (throttled_s() - before) / seconds if before is not None and seconds > 0 else None
    return rc, seconds, over


def worker(kind, cores):
    while True:
        j = take(kind)
        if j is None:
            return
        t0, tries, error = time.time(), 1, None
        rc, seconds, over = None, 0.0, None
        try:
            if not os.path.isdir(j["cwd"]):
                raise FileNotFoundError(f"{j['cwd']} is not there")
            behind = [n["name"] for n in JOBS if n["name"] in j["needs"] and not (os.path.exists(n["done"]) and os.path.getsize(n["done"]))]
            if behind:  # xcache_NAME without decode_NAME's result: the compile cache was not filled, the check would find nothing
                raise RuntimeError(f"the job it comes behind left no result ({', '.join(behind)}): still to run")
            rc, seconds, over = run(j, cores)
            if kind == "timed" and rc == 0 and (over or 0) > 0.2 and os.path.exists(j["done"]):  # over the CPU quota: the timing is disturbed; once more
                os.replace(j["done"], j["done"].replace(".json", ".disturbed.json"))
                rc, seconds, over = run(j, cores)
                tries = 2
            if rc == 137 and memory_stop(j["log"]):  # no result: it is still to run (acc/verdict.py: an "error" says nothing about the state)
                error = "stopped by the guard for the container's memory, not its own: still to run"
            elif kind != "cpu" and rc == QUEUE_REFUSED:
                error = "the queue refused the job (tools/gpuq.py, status 75: see its log): still to run"
            elif rc == TOLD_TO_STOP:
                error = "the job was told to stop (status 143): still to run"
            if error and j["done"].endswith(".json") and os.path.exists(j["done"]):
                os.replace(j["done"], j["done"] + ".stopped")
            elif error is None and j["done"].endswith(".rc"):
                with open(j["done"], "w") as f:
                    f.write(f"{rc}\n")
        except Exception as e:  # the job could not be started (no such directory, no wrapper): nothing about the state either
            error = (str(e) if isinstance(e, RuntimeError) else f"could not be started: {type(e).__name__}: {e}")[:300]
            seconds = time.time() - t0
        ok = error is None and os.path.exists(j["done"]) and os.path.getsize(j["done"]) > 0
        with lock:
            j["state"] = "done" if ok else "failed"
            with open(f"{OUT}/jobs.jsonl", "a") as f:
                f.write(json.dumps({"job": j["name"], "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rc": rc, "seconds": round(seconds, 1), "kind": kind, "cores": cores,
                                    "cpu_throttled_per_s": over, "tries": tries, "done": ok, "log": j["log"], **({"error": error} if error else {})}) + "\n")
            left = sum(x["state"] in ("waiting", "running") for x in JOBS)
            print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']}: {'done' if ok else f'NOT RUN ({error})' if error else f'FAILED rc {rc}'} in {seconds:.0f} s; {left} jobs left", flush=True)
            lock.notify_all()


threads = [threading.Thread(target=worker, args=("timed", CORES.timed()))] if "timed" in KINDS else []
threads += [threading.Thread(target=worker, args=("gpu", c)) for c in GPU_CORES] if "gpu" in KINDS else []
threads += [threading.Thread(target=worker, args=("cpu", c)) for c in CPU] if "cpu" in KINDS else []
for t in threads:
    t.start()
for t in threads:
    t.join()
print("CHECKS DONE", flush=True)
