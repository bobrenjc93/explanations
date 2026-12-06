#!/usr/bin/env python3
"""class_tests.py --tree TREE --boot BOOT --file NAME --out DIR [--device cpu|cuda] [--cores SPEC] [--per N]
[--limit S] [--shard K/N] [--task TASK | --lane WRAPPER] [--no-again] [--list]: ONE TEST FILE OF A TREE, ONE CLASS A PROCESS, each
class with a time limit of its own, so that the file ENDS: a class that hangs or is slow costs its own limit and
nothing else, and what it leaves undone is said by name.

NEW in hill11 (the eleventh climb). Why: in the tenth climb's chain the longer test files of torch.vm ran as whole
files (test_vm_gate.py as four processes by class, two hours each; test_vm.py with the GPU as ONE job of 25
minutes). Two of the four processes and the GPU job hit their limits on both sources, nothing could be held against
the starting source, and the side's last state stayed "pending" for good; a class name that exists only for CUDA
(`instantiate_device_type_tests(..., only_for="cuda")`) was asked for by its CPU name and showed as a loader error.
The model is /home/dev/local/cfgloop/r29/merge/work/cpu_gate.py (and the tenth's work_setup/gpu_gate/gpu_gate.py),
which ran the four files of the pull request's head to the end this way: 265 classes, the longest 1,822 s on the
CPU and 1,900 s with the GPU.

  TREE/test/NAME.py is read (not imported) for its classes: every class whose name starts with Test or that derives
  from a TestCase; a class handed to instantiate_device_type_tests is DEVICE-GENERIC and exists as NameCPU and
  NameCUDA, less what only_for= / except_for= take away.
  --device cpu   (default) every plain class, and the CPU variant of every device-generic class that has one. Each
                 class is `python test/NAME.py CLASS` in TREE with PYTHONPATH=BOOT and CUDA_VISIBLE_DEVICES empty,
                 pinned to --per cores (default 2: a test that counts what two threads did fails one time in three
                 on a single core) of --cores, under tools/guard.py (32 GB, --limit seconds, default 3600).
  --device cuda  what a CPU run does not cover: the CUDA variant of every device-generic class that has one, and
                 every plain class (their tests that need a device are skipped on the CPU). Each class is ONE
                 UNTIMED JOB OF THE QUEUE (TASK/acc/gpu_lane: --task, or the wrapper itself: --lane, which is how
                 acc/run_checks.py names its own directory's; HILL_CORES is --cores, HILL_TIMEOUT is --limit,
                 default 1800): a timed job waits for one class at most, not for a file.
  --shard K/N    the K-th of N lists of this file's classes (about as many tests each; the same lists for the same
                 file: tools/gate_shards.py's rule, on the names this device has).
  A class that ends with a failing test, or that does not end within its limit, is run ONCE MORE (--no-again: not):
  a test fails when it fails both times, a class did not end when it did not end twice.
  One record per class in DIR/CLASS.json (with DIR/CLASS.log, CLASS.again.log); a class that has one is not run
  again, so the run can be stopped and started. --list prints the classes and runs nothing.

What it prints, at the end, is in unittest's own form, because acc/verdict.py reads a test job's log so
(`FAIL: test (class)`, `ERROR: ...`, `Ran N tests in ...`):
  FAIL: / ERROR: test_x (__main__.TestY.test_x)     a test that failed both times
  ERROR: TestY (did not run to the end)             a class that hit its limit both times (or died without unittest's
                                                    last line): held against the starting source's as a test is
  Ran N tests in S s                                ONLY when every class has said something about the tree. A class
                                                    that did not run for a reason that is not the tree's (the queue
                                                    refused the job, it was told to stop, the guard stopped it for
                                                    the CONTAINER's memory) has no record, there is no `Ran` line,
                                                    and the exit status says which: 75, 143, 137 (with the guard's
                                                    line last, as acc/run_checks.py looks for it).
Exit status otherwise: 0 every class OK; 1 something failed or did not end.
HILL_CLASS_LIMIT_S: a class's limit where --limit is not given (a TRIAL of the chain on made-up test files:
work_setup/start11/mk_tests_trial.py; the chain itself sets neither)."""
import argparse, ast, json, os, re, subprocess, sys, threading, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = "/home/dev/local/g/pytorch-env/bin"
NOT_RUN = {75: "the queue refused the job", 143: "told to stop"}

p = argparse.ArgumentParser()
p.add_argument("--tree", required=True); p.add_argument("--boot", required=True); p.add_argument("--file", required=True); p.add_argument("--out", required=True)
p.add_argument("--device", default="cpu", choices=("cpu", "cuda")); p.add_argument("--cores"); p.add_argument("--per", type=int, default=2)
p.add_argument("--limit", type=int); p.add_argument("--shard", default="1/1"); p.add_argument("--task"); p.add_argument("--lane"); p.add_argument("--no-again", action="store_true")
p.add_argument("--list", action="store_true")
a = p.parse_args()
a.tree, a.boot, a.out = (os.path.abspath(x) for x in (a.tree, a.boot, a.out))  # a class runs IN the tree: a relative boot would select nothing there
if not os.path.exists(f"{a.boot}/sitecustomize.py"):
    sys.exit(f"class_tests: {a.boot}/sitecustomize.py is not there: nothing would select the tree, and the tests would run on the build's own torch")
FILE = a.file[:-3] if a.file.endswith(".py") else a.file
LIMIT = a.limit or int(os.environ.get("HILL_CLASS_LIMIT_S") or (3600 if a.device == "cpu" else 1800))


def classes(path, device):
    """([(tests, name to run)], [names this device does not have]) for the source of one test file."""
    tree = ast.parse(open(path).read())
    generic = {}
    for e in tree.body:
        call = e.value if isinstance(e, ast.Expr) and isinstance(e.value, ast.Call) else None
        if call is None or getattr(call.func, "id", getattr(call.func, "attr", "")) != "instantiate_device_type_tests" or not call.args or not isinstance(call.args[0], ast.Name):
            continue
        have = {"cpu", "cuda"}
        for k in call.keywords:
            try:
                value = ast.literal_eval(k.value)
            except ValueError:
                continue  # not a literal: both names are tried, and one the file does not make is told apart when it runs
            named = {value} if isinstance(value, str) else set(value or ())
            if k.arg == "only_for" and named:
                have &= named
            elif k.arg == "except_for":
                have -= named
        generic[call.args[0].id] = have
    run, absent = [], []
    for e in tree.body:
        if isinstance(e, ast.ClassDef) and (e.name.startswith("Test") or any(ast.unparse(b).endswith("TestCase") for b in e.bases)):
            n = sum(isinstance(m, ast.FunctionDef) and m.name.startswith("test") for m in e.body)
            if e.name not in generic:
                run.append((n, e.name))
            elif device in generic[e.name]:
                run.append((n, e.name + device.upper()))
            else:
                absent.append(e.name + device.upper())
    return run, absent


def shard(found, k, n):
    """tools/gate_shards.py's lists: the classes by falling number of tests, each to the list with the fewest so far."""
    lists = [[0, []] for _ in range(n)]
    for tests, name in sorted(found, key=lambda c: (-c[0], c[1])):
        least = min(lists, key=lambda l: l[0])
        least[0] += tests
        least[1].append((tests, name))
    return lists[k - 1][1]


found, absent = classes(f"{a.tree}/test/{FILE}.py", a.device)
K, N = (int(x) for x in a.shard.split("/"))
todo = shard(found, K, N)
if a.list:
    print(f"{a.tree}/test/{FILE}.py, {a.device}, list {K} of {N}: {len(todo)} of {len(found)} classes, {sum(t for t, _ in todo)} tests written in them" + (f"; not made for {a.device}: {', '.join(absent)}" if absent else ""))
    for tests, name in todo:
        print(f"  {tests:5d} {name}")
    sys.exit(0)
LANE = a.lane or (f"{H}/{a.task}/acc/gpu_lane" if a.task else None)
if a.device == "cuda" and not (LANE and os.access(LANE, os.X_OK)):
    sys.exit(f"class_tests: --device cuda needs --task or --lane (the classes are jobs of TASK/acc/gpu_lane); {LANE} is not that")
if not a.cores:
    sys.exit("class_tests: --cores")
os.makedirs(a.out, exist_ok=True)
cores = []
for part in a.cores.split(","):
    lo, _, hi = part.partition("-")
    cores += range(int(lo), int(hi or lo) + 1)
lanes = [cores] if a.device == "cuda" else [cores[i:i + a.per] for i in range(0, len(cores) - a.per + 1, a.per)] or [cores]
base = dict(os.environ)
base["PATH"] = f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{base['PATH']}"
base["PYTHONPATH"] = a.boot
ext = base.get("TORCH_EXTENSIONS_DIR")


def spec(mine):
    return ",".join(str(c) for c in mine)


def once(name, mine, lane, log):
    """One class, one process: (status, what its log says)."""
    env = dict(base)
    if ext:  # two processes that build the same C++ extension in one directory disturb each other
        env["TORCH_EXTENSIONS_DIR"] = f"{ext}/lane{lane}"
    if a.device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(len(mine)))
        argv = ["taskset", "-c", spec(mine), "python3", "-I", f"{H}/tools/guard.py", "32", str(LIMIT), "python", f"test/{FILE}.py", name]
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update(HILL_CORES=a.cores, HILL_TIMEOUT=str(LIMIT), HILL_BOOT=a.boot)
        argv = [LANE, "python", f"test/{FILE}.py", name]
    with open(log, "w") as out:
        rc = subprocess.run(argv, cwd=a.tree, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    text = open(log, errors="replace").read()
    ran = re.findall(r"^Ran (\d+) tests? in", text, re.M)
    last = re.findall(r"^(OK|FAILED)(?: \((.*)\))?\s*$", text, re.M)
    bad = sorted(set(re.findall(r"^((?:FAIL|ERROR): \S+(?: \([^)\n]*\))?)", text, re.M)))
    guard = re.findall(r"guard: stopped at ([\d.]+) GB held, container at ([\d.]+) of its limit", text)
    r = {"rc": rc, "ran": int(ran[-1]) if ran else None, "last": last[-1][0] if last else None, "detail": last[-1][1] if last else None, "bad": bad}
    if rc in NOT_RUN:
        r["not_run"] = NOT_RUN[rc]
    elif rc == 137 and guard and float(guard[-1][0]) < 28.0 and float(guard[-1][1]) >= 0.5:
        r["not_run"] = "stopped by the guard for the container's memory, not its own"
        r["guard_line"] = f"guard: stopped at {guard[-1][0]} GB held, container at {guard[-1][1]} of its limit"
    elif r["ran"] == 1 and len(bad) == 1 and "_FailedTest" in bad[0] and f"has no attribute '{name}'" in text:
        r["no_such_class"] = True  # the file does not make this name on this device (an only_for that is not a literal)
    return r


results, lock, stop = {}, threading.Lock(), []


def lane(i, mine):
    while True:
        with lock:
            if not todo or stop:
                return
            tests, name = todo.pop(0)
        done = f"{a.out}/{name}.json"
        if os.path.exists(done):
            with lock:
                results[name] = json.load(open(done))
            continue
        t0 = time.time()
        first = once(name, mine, i, f"{a.out}/{name}.log")
        r = dict(first, name=name, tests_written=tests, seconds=None, runs=1)
        if "not_run" not in first and not first.get("no_such_class") and (first["ran"] is None or first["last"] != "OK") and not a.no_again:
            second = once(name, mine, i, f"{a.out}/{name}.again.log")
            r["runs"] = 2
            r["first"] = {k: first[k] for k in ("rc", "ran", "last", "bad")}
            if "not_run" in second:
                r["not_run"] = second["not_run"]
                if "guard_line" in second:
                    r["guard_line"] = second["guard_line"]
            elif second["ran"] is not None and (first["ran"] is None or second["last"] == "OK"):
                r.update({k: second[k] for k in ("rc", "ran", "last", "detail", "bad")})  # it ended this time, or it ended clean: the second run is the class's
            elif first["ran"] is not None and second["ran"] is not None:
                r.update(rc=second["rc"], bad=sorted(set(first["bad"]) & set(second["bad"])))  # a test fails when it fails both times
                r["last"] = "FAILED" if r["bad"] else "OK"
        r["seconds"] = round(time.time() - t0, 1)
        r["verdict"] = ("NOT RUN" if "not_run" in r else "NO SUCH CLASS" if r.get("no_such_class") else "DID NOT END" if r["ran"] is None else "OK" if not r["bad"] else "FAILED")
        with lock:
            results[name] = r
            if r["verdict"] == "NOT RUN":  # nothing about the tree: no record, and the rest is left for the next run
                stop.append(r)
            else:
                with open(done + ".new", "w") as f:
                    json.dump(r, f)
                os.replace(done + ".new", done)
            if r["verdict"] not in ("OK", "NO SUCH CLASS"):
                print(f"class_tests: {FILE} {name}: {r['verdict']} after {r['seconds']:.0f} s, {r['runs']} run(s): rc {r['rc']}, ran {r['ran']}, {r.get('not_run') or r['bad'][:4]}", flush=True)


t0 = time.time()
threads = [threading.Thread(target=lane, args=(i, mine)) for i, mine in enumerate(lanes)]
for t in threads:
    t.start()
for t in threads:
    t.join()
seconds = time.time() - t0
ended = {n: r for n, r in results.items() if r["verdict"] in ("OK", "FAILED")}
did_not_end = sorted(n for n, r in results.items() if r["verdict"] == "DID NOT END")
no_such = sorted(n for n, r in results.items() if r["verdict"] == "NO SUCH CLASS")
bad = sorted({b for r in ended.values() for b in r["bad"]})
summary = {"file": FILE, "device": a.device, "shard": a.shard, "tree": a.tree, "limit_s": LIMIT, "lanes": [spec(m) for m in lanes], "seconds": round(seconds, 1),
           "classes": len(results), "tests": sum(r["ran"] or 0 for r in ended.values()), "failed": bad, "did_not_end": did_not_end, "no_such_class": no_such, "not_made_for_device": absent,
           "not_run": [{"name": r["name"], "why": r["not_run"]} for r in stop], "left": len(todo), "longest": sorted(((r["seconds"], n) for n, r in results.items()), reverse=True)[:5]}
with open(f"{a.out}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"class_tests: {a.tree}/test/{FILE}.py, {a.device}, list {a.shard}: {len(results)} classes in {seconds:.0f} s on lanes {summary['lanes']}; the longest: " + ", ".join(f"{n} {s:.0f} s" for s, n in summary["longest"][:3]))
if absent:
    print(f"class_tests: not made for {a.device} by the file (not asked for): {', '.join(absent)}")
if no_such:
    print(f"class_tests: asked for and not made on this device (no test, no failure): {', '.join(no_such)}")
print("=" * 70)
for line in bad:
    print(line)
for name in did_not_end:
    print(f"ERROR: {name} (did not run to the end)")
print("-" * 70)
if stop or todo:
    why = stop[0]
    print(f"class_tests: {len(stop)} class(es) DID NOT RUN ({why['name']}: {why['not_run']}) and {len(todo)} were left: nothing is said about the file; run the job again")
    if why.get("guard_line"):
        print(why["guard_line"])
    sys.exit(137 if why.get("guard_line") else why["rc"] if why["rc"] in NOT_RUN else 143)
print(f"Ran {summary['tests']} tests in {seconds:.3f}s")
print()
print("OK" if not bad and not did_not_end else f"FAILED (failures={len(bad)}, classes that did not end={len(did_not_end)})")
sys.exit(0 if not bad and not did_not_end else 1)
