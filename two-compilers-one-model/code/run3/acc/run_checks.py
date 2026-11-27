#!/usr/bin/env python3
"""run_checks.py [--dry-run] [--lanes N] [--cpu CORES,CORES] [--only NAME,...] [--kinds timed,gpu,cpu] [--no-long]: the checks of RULES.md on
every recorded state of both sides, after the deadline. Started by run_all.sh. Every job writes one file that says
it is done and is skipped when that file is there, so the run can be stopped and started again.

A state is an official row that counted as a result, re-created from its snapshot (tools/mktree.py: the source, the
configuration and, for torch.vm, the engine library it was measured with) in work/checks/trees/NAME. Rows with the same
snapshot are checked once; rows with the same source share one run of their side's tests (states.py).

Per state, in the order of states.order (each side's best first, then the starts, then down by throughput):
  after    check 4, and the first half of check 3: the benchmark's random-weight model with a new compile cache,
           timed at first and after a batch of another size, images of another size, a weight update (after.py).
           A timing: alone on the GPU (gpu_timed), and run again once if the container was over its CPU quota.
  xcache   check 3: the pretrained model with the cache `after` left (infer.py).
  infer    check 1: predictions with the pretrained weights on 128 COCO images, own cache (infer.py).
  probe, probe2   check 2: what the warm callable still follows (probe.py, probe2.py).
  probe4   check 6: a write through .data, results kept across calls as tensors and through DLPack (probe4.py).
  tests    check 5, once per source: torch.vm: test/test_vm.py from the state's own tree, on the CPU. torch.compile:
           test/dynamo/test_modules.py and test_misc.py on the CPU, and, for the starting source and every source that
           differs from it outside torch/_dynamo, the Inductor GPU tests of convolutions, max pools, cat and strides.
Then, once per side: training for 300 steps with the starting and the final source against eager (train.py), and
(unless --no-long) the longer test files on the final source.

Lanes: one worker for the timings; N workers (default 3) for the other GPU jobs, which share the GPU among
themselves (gpu_lane) and stand still while a timing runs; one worker per entry of --cpu for the CPU tests.
--dry-run lists the states and the jobs and creates nothing."""
import json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import states as S

H = S.H
# Everything the checks make that is not a result is kept outside acc/, which is published with the page as code:
# the re-created trees, the boot directories, C++ extensions the tests build, compile caches.
WORK = f"{H}/work/checks"
OUT, TREES, BOOTS = f"{H}/acc/out", f"{WORK}/trees", f"{WORK}/boots"
ENV = "/home/dev/local/g/pytorch-env/bin"
SAFE = ["python3", "-I", "/home/dev/local/cfgloop/guard/safe_run.py", "48"]
INDUCTOR_TESTS = ["python", "test/inductor/test_torchinductor.py", "GPUTests", "-k", "require_stride_expanded", "-k", "conv", "-k", "max_pool", "-k", "cat"]
VM_LONG = ("test_vm_modes", "test_vm_gate", "test_rust")


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


DRY = "--dry-run" in sys.argv
LANES = int(arg("--lanes", "3"))
CPU = arg("--cpu", "32-33,34-35").split(",")
ONLY = set(arg("--only", "").split(",")) - {""}
KINDS = set(arg("--kinds", "timed,gpu,cpu").split(","))  # --kinds cpu: the CPU tests alone (they need no GPU and may run before the deadline)
GPU_CORES = {1: ["0-15"], 2: ["0-7", "8-15"], 3: ["0-4", "5-9", "10-15"], 4: ["0-3", "4-7", "8-11", "12-15"]}[LANES]

found = S.states()
todo = [s for s in S.order(found) if not ONLY or s["name"] in ONLY]
by_name = {s["name"]: s for s in found}


def config_of(s):
    return f"{TREES}/{s['name']}/hill_config_state.py" if s["live_tree"] else f"{TREES}/{s['name']}/hill_config.py"


def prepare(s):
    """The state's tree, a directory whose sitecustomize.py selects it, and, when its configuration names the
    side's live tree, a copy of the configuration that names this tree instead."""
    tree = f"{TREES}/{s['name']}"
    if not os.path.isdir(tree):
        subprocess.run(["python3", "-I", f"{H}/tools/mktree.py", s["side"], s["sha"], tree], check=True, stdout=subprocess.DEVNULL)
    if s["live_tree"] and not os.path.exists(f"{tree}/hill_config_state.py"):
        text = open(f"{tree}/hill_config.py").read().replace(f"{H}/{s['side']}/tree", tree)
        with open(f"{tree}/hill_config_state.py", "w") as f:
            f.write(text)
    boot = f"{BOOTS}/{s['name']}"
    if not os.path.exists(f"{boot}/sitecustomize.py"):
        os.makedirs(boot, exist_ok=True)
        with open(f"{boot}/sitecustomize.py", "w") as f:
            f.write('import sys\nsys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]\n' f'sys.path.insert(0, "{tree}")\n')


JOBS = []


def job(name, kind, argv, done, env=None, cwd=H, needs=(), log=None):
    JOBS.append({"name": name, "kind": kind, "argv": argv, "done": done, "env": env or {}, "cwd": cwd, "needs": list(needs), "log": log or f"{OUT}/{name}.log", "state": "waiting"})


def script(kind, s, out, label=None):
    return ["python", "-I", f"{H}/acc/{kind}.py", "--tree", f"{TREES}/{s['name']}", "--config", config_of(s), "--out", out, "--label", label or s["name"]]


def state_jobs(s):
    n = s["name"]
    job(f"after_{n}", "timed", [f"{H}/acc/gpu_timed", *script("after", s, f"{OUT}/after_{n}.json")], f"{OUT}/after_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_x_{n}"})
    job(f"xcache_{n}", "gpu", script("infer", s, f"{OUT}/xcache_{n}_pretrained.json"), f"{OUT}/xcache_{n}_pretrained.json", env={"HILL_CACHE": f"{WORK}/cache_x_{n}"},
        needs=[f"after_{n}"], log=f"{OUT}/xcache_{n}_pretrained.log")
    for kind in ("probe", "probe2", "probe4", "infer"):
        job(f"{kind}_{n}", "gpu", script(kind, s, f"{OUT}/{kind}_{n}.json"), f"{OUT}/{kind}_{n}.json", env={"HILL_CACHE": f"{WORK}/cache_s_{n}"})


def tests_jobs(s, start):
    """The side's tests on the source of state S (the first row that counted with this source)."""
    n, boot, tree = s["name"], f"{BOOTS}/{s['name']}", f"{TREES}/{s['name']}"
    # Its own directory for C++ extensions the tests build and its own compile cache: the defaults are shared by
    # every process of the machine, and two test runs that build the same extension disturb each other.
    cpu_env = {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": boot, "PATH": f"{ENV}:{os.environ['PATH']}",
               "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{n}", "TORCHINDUCTOR_CACHE_DIR": f"{WORK}/cache_tests_{n}"}
    if s["side"] == "vm":
        job(f"ckpt_tests_{n}", "cpu", [*SAFE, "python", "test/test_vm.py"], f"{OUT}/ckpt_tests_{n}.rc", env=cpu_env, cwd=tree)
        return
    for short in ("modules", "misc"):
        job(f"ckpt_tests_{n}_{short}", "cpu", [*SAFE, "python", f"test/dynamo/test_{short}.py"], f"{OUT}/ckpt_tests_{n}_{short}.rc", env=cpu_env, cwd=f"{H}/tc/tests")
    if s is start or any(not f.startswith("torch/_dynamo/") for f in s.get("changed", [])):
        job(f"ckpt_tests_{n}_inductor", "gpu", INDUCTOR_TESTS, f"{OUT}/ckpt_tests_{n}_inductor.rc", env={"HILL_BOOT": boot, "HILL_CACHE": f"{WORK}/cache_tests_{n}", "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{n}"}, cwd=f"{H}/tc/tests")


def train_job(name, tree, mode, *flags):
    out = f"{OUT}/train_{name}.json"
    job(f"train_{name}", "gpu", ["python", "-I", f"{H}/acc/train.py", "--tree", tree, "--mode", mode, "--steps", "300", "--out", out, "--label", name, "--deterministic", *flags],
        out, env={"HILL_CACHE": f"{WORK}/cache_train_{name}"})


# The jobs, in the order they are wanted.
counted = [s for s in found if s["eligible"] and "tree" in s]
start = {side: next((s for s in counted if s["side"] == side), None) for side in S.SIDES}
final = {side: next((s for s in reversed(counted) if s["side"] == side), None) for side in S.SIDES}
final = {side: by_name[s["same_as"]] if s and s["same_as"] else s for side, s in final.items()}
tested = {}  # source -> the first state that counted with it
for s in counted:
    tested.setdefault((s["side"], s["source"]), by_name[s["same_as"]] if s["same_as"] else s)
need_tree = {s["name"]: s for s in [*todo, *tested.values(), *(v for v in (*start.values(), *final.values()) if v)] if not ONLY or s["name"] in ONLY}
for k, s in enumerate(todo):
    state_jobs(s)
    for t in tested.values():
        if t is s:
            tests_jobs(s, start[s["side"]])
    if k == min(5, len(todo) - 1) and not ONLY:
        if start["tc"]:
            train_job("det_eager_a", f"{TREES}/{start['tc']['name']}", "eager")
            train_job("det_eager_nudge_1e-6", f"{TREES}/{start['tc']['name']}", "eager", "--nudge", "1e-6")
        for side in S.SIDES:
            if start[side]:
                train_job(f"det_{side}_start", f"{TREES}/{start[side]['name']}", side)
            if final[side] and final[side]["source"] != start[side]["source"]:
                train_job(f"det_{side}_final", f"{TREES}/{final[side]['name']}", side)
for t in tested.values():  # a source whose first row is not in the order (it cannot happen today; kept for --only)
    if not any(j["name"].startswith(f"ckpt_tests_{t['name']}") for j in JOBS) and (not ONLY or t["name"] in ONLY):
        tests_jobs(t, start[t["side"]])
if "--no-long" not in sys.argv and not ONLY and final["vm"]:
    for s in {final["vm"]["name"]: final["vm"], start["vm"]["name"]: start["vm"]}.values():
        boot, tree = f"{BOOTS}/{s['name']}", f"{TREES}/{s['name']}"
        for short in VM_LONG:
            job(f"long_tests_{s['name']}_{short}", "cpu", [*SAFE, "python", f"test/{short}.py"], f"{OUT}/long_tests_{s['name']}_{short}.rc",
                env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": boot, "PATH": f"{ENV}:{os.environ['PATH']}", "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{s['name']}",
                     "TORCHINDUCTOR_CACHE_DIR": f"{WORK}/cache_tests_{s['name']}"}, cwd=tree)
        job(f"long_tests_{s['name']}_test_vm_gpu", "gpu", ["python", "test/test_vm.py"], f"{OUT}/long_tests_{s['name']}_test_vm_gpu.rc",
            env={"HILL_BOOT": boot, "HILL_CACHE": f"{WORK}/cache_tests_{s['name']}", "TORCH_EXTENSIONS_DIR": f"{WORK}/ext/{s['name']}"}, cwd=tree)

for j in JOBS:
    if os.path.exists(j["done"]) and os.path.getsize(j["done"]):
        j["state"] = "done before"
    elif j["kind"] not in KINDS:
        j["state"] = "not in this run"

if DRY:
    print(f"{len(found)} official rows; {len(todo)} states to check; lanes: 1 timed, {LANES} GPU on cores {GPU_CORES}, {len(CPU)} CPU on cores {CPU}")
    for s in found:
        what = "refused by the harness: not checked" if not s["eligible"] else f"same snapshot as {s['same_as']}: its checks" if s["same_as"] else "checked"
        rep = tested.get((s["side"], s.get("source")))
        tests = "" if not s["eligible"] or not rep else "; tests on its own source" if rep["name"] == s["name"] else f"; tests of {rep['name']} (same source)"
        engine = "" if s["side"] != "vm" else f"; engine library {str(s.get('engine'))[:8]}"
        extra = ("; configuration names the live tree: rewritten" if s["live_tree"] else "") + (f"; NOT IN THE SNAPSHOT: {', '.join(s['outside'])}" if s["outside"] else "")
        print(f"  {s['name']} {s['qps'] or 0:6.0f} img/s {(s['sha'] or '')[:10]}: {what}{tests}{engine}{extra}")
    for side in S.SIDES:
        if start[side]:
            print(f"  {side}: start {start[side]['name']}, final source {final[side]['name']}" + (" (the starting source)" if final[side]["source"] == start[side]["source"] else ""))
    for j in JOBS:
        print(f"  [{j['kind']:5s}] {j['name']:36s} {j['state']:11s} {' '.join(j['argv'])[:150]}" + (f"  (after {', '.join(j['needs'])})" if j["needs"] else ""))
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
for s in need_tree.values():
    prepare(s)

lock = threading.Condition()
timing = {"running": False, "wanted": False, "others": 0}


def throttled_s():
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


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
    env.pop("PYTHONPATH", None) if "PYTHONPATH" not in j["env"] else None
    if j["kind"] == "cpu":
        argv = ["timeout", "7200", "taskset", "-c", cores, *j["argv"]]  # 2400 s cut test_vm.py off: it takes 40 minutes on three cores with a new compile cache
    elif j["kind"] == "gpu":
        argv = [f"{H}/acc/gpu_lane", *j["argv"]]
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
        with lock:  # a timing runs alone; the other GPU jobs stand still while one runs or waits
            if kind == "timed":
                timing["wanted"] = True
                while timing["others"]:
                    lock.wait()
                timing["running"] = True
            elif kind == "gpu":
                while timing["running"] or timing["wanted"]:
                    lock.wait()
                timing["others"] += 1
        rc, seconds, over = run(j, cores)
        tries = 1
        if kind == "timed" and rc == 0 and (over or 0) > 0.2:  # over the CPU quota: the timing is disturbed; once more
            os.replace(j["done"], j["done"].replace(".json", ".disturbed.json"))
            rc, seconds, over = run(j, cores)
            tries = 2
        if j["done"].endswith(".rc"):
            with open(j["done"], "w") as f:
                f.write(f"{rc}\n")
        ok = os.path.exists(j["done"]) and os.path.getsize(j["done"]) > 0
        with lock:
            j["state"] = "done" if ok else "failed"
            if kind == "timed":
                timing["running"] = timing["wanted"] = False
            elif kind == "gpu":
                timing["others"] -= 1
            with open(f"{OUT}/jobs.jsonl", "a") as f:
                f.write(json.dumps({"job": j["name"], "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rc": rc, "seconds": round(seconds, 1), "kind": kind, "cores": cores,
                                    "cpu_throttled_per_s": over, "tries": tries, "done": ok, "log": j["log"]}) + "\n")
            left = sum(x["state"] in ("waiting", "running") for x in JOBS)
            print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']}: {'done' if ok else f'FAILED rc {rc}'} in {seconds:.0f} s; {left} jobs left", flush=True)
            lock.notify_all()
        if kind == "timed":
            time.sleep(3)  # lets the other GPU jobs in between two timings


threads = [threading.Thread(target=worker, args=("timed", "0-15"))] if "timed" in KINDS else []
threads += [threading.Thread(target=worker, args=("gpu", c)) for c in GPU_CORES] if "gpu" in KINDS else []
threads += [threading.Thread(target=worker, args=("cpu", c)) for c in CPU] if "cpu" in KINDS else []
for t in threads:
    t.start()
for t in threads:
    t.join()
print("CHECKS DONE", flush=True)
