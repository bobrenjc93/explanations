#!/usr/bin/env python3
"""measure.py TASK SIDE [--official NOTE] [--probes]: the throughput of SIDE's (tc or vm) current state on TASK
(a task of tasks.json).
measure.py TASK base --name NAME --config FILE [--boot DIR]: a reference measurement on an unchanged tree
(TASK/base/log.jsonl).

Without --official: one process of TASK/bench.py, nothing recorded as a result (a quick look; logged as "quick").
With --official NOTE: the state is snapshotted, bench.py is run in three processes (the last with the probes),
and a row goes into TASK/SIDE/log.jsonl: the median of the three, whether the results were right, which files
differ from the start. If the three differ by more than 5% of their median, two more processes are run and the
row is the median of five. The official rows are the result of the experiment.

Every process times two throughputs on the same calls (bench.py says how): `qps`, with a synchronization after
every call (the headline, as in the fourth and fifth climb), and `qps_unsynced`, the calls back to back with one
synchronization per block, the caller keeping every result until then. A row carries both, and eager's both.

The container this runs in has a CPU quota (36 CPUs for everything in it); when it is over the quota every process
in it is slowed, also one on cores nothing else uses, and a timing taken then is too low. So before each process
this waits (up to four minutes) until the container is not being throttled, bench.py reads the container's
throttle counter around what it times, and a process whose counter moved while it timed is THROWN AWAY and run
again (at most four times per measurement; after that the row is recorded and marked "disturbed").

Strays. Before each process, with the machine's GPU lock held exclusively (so nothing that keeps to the locks is on
the GPU), this looks for what should not be there: a process with memory on the GPU, and a process that is busy on
a timing core. It waits up to a minute for them to go; one that stays is named in the row ("strays"), the row is
marked "disturbed", and the measurement says so: its number may be too low. A process of bench.py is run under
tools/guard.py, which stops the whole process when its time limit passes, not only a wrapper.

Two locks. /home/dev/local/hill6/gpu.lock is held for the whole measurement: one GPU job at a time over both
sides and all tasks. The machine's GPU is also used by test jobs of other work, which hold
/home/dev/local/cfgloop/r28/gpu_timed.lock shared; each timed process here holds that lock exclusively, for
exactly as long as it runs, and gives it back between processes. While a process waits for it, it keeps a file in
/home/dev/local/cfgloop/r28/gpu_want/ (the machine's protocol: untimed jobs then wait their turn behind it). Every process is pinned to the timing cores
(cores.json) and records the machine's 1-minute load and what else had memory on the GPU when it started and ended.
Not to be changed by either side."""
import argparse, fcntl, json, os, statistics, subprocess, sys, time

H = "/home/dev/local/hill6"
ENV = "/home/dev/local/g/pytorch-env/bin"
SHARED_LOCK = "/home/dev/local/cfgloop/r28/gpu_timed.lock"
WANT = "/home/dev/local/cfgloop/r28/gpu_want"  # a file here while a timed job WAITS for the lock: untimed jobs then wait (gpu_excl.sh / gpu_shared.sh)
CORES = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{H}/cores.json"))["timed"]  # HILL_CORES_JSON: a dry run on other cores
UNIT = {task: v["unit"] for task, v in json.load(open(f"{H}/tasks.json")).items()}
ALLOWED_THROTTLE_S = 0.05  # CPU-seconds of throttling while a process timed: more, and it is thrown away
MAX_THROWN = 1 if os.environ.get("HILL_DRY_PROCESSES") else 4  # a dry run of the harness on a loaded machine does not wait for a quiet one
parser = argparse.ArgumentParser()
parser.add_argument("task", choices=tuple(UNIT))
parser.add_argument("side", choices=("tc", "vm", "base"))
parser.add_argument("--official", metavar="NOTE")
parser.add_argument("--probes", action="store_true")
parser.add_argument("--name", help="base only: the name of the configuration")
parser.add_argument("--config", help="base only: the configuration file")
parser.add_argument("--boot", help="base only: the directory whose sitecustomize.py selects the tree")
parser.add_argument("--foreign-tree", action="store_true", help="base only: the tree is somebody else's build, read in place: Python writes no bytecode into it")
parser.add_argument("--cores", help="base only: other cores than the timing cores of cores.json")
parser.add_argument("--limit", type=float, default=1500.0, metavar="SECONDS", help="base only: a process is stopped after SECONDS")
parser.add_argument("--give-way", type=float, default=0.0, metavar="SECONDS", help="between two processes the experiment's GPU lock is given back for SECONDS (a measurement taken beside a climb of another task)")
args = parser.parse_args()
task, side = args.task, args.side
T, unit = os.path.join(H, task), UNIT[args.task]
D = os.path.join(T, side)
if side == "base":
    if not (args.name and args.config):
        sys.exit("measure: base needs --name and --config")
    args.official = args.official or args.name
    config_path = os.path.abspath(args.config)
    boot = os.path.abspath(args.boot or os.path.join(D, "boot"))
    CORES = args.cores or CORES
else:
    config_path, boot = os.path.join(D, "config.py"), os.path.join(D, "boot")
    args.limit = 1500.0
now = time.time()
deadline = None
if os.path.exists(os.path.join(D, "deadline")):
    deadline = float(open(os.path.join(D, "deadline")).read())
if args.official and deadline and now > deadline:
    sys.exit("measure: the deadline has passed; no more official measurements.")

env = dict(os.environ)
env["PATH"] = f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{env['PATH']}"
env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(D, "cache" if side != "base" else f"cache_{args.name}")
env.pop("CUDA_VISIBLE_DEVICES", None)
env["PYTHONPATH"] = boot
env["HF_HUB_OFFLINE"], env["TRANSFORMERS_OFFLINE"] = "1", "1"
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    env.pop(name, None)
if args.foreign_tree:
    env["PYTHONDONTWRITEBYTECODE"] = "1"
os.makedirs(os.path.join(D, "out"), exist_ok=True)


def git(repo, *command):
    return subprocess.run(["git", "-C", repo, "-c", "user.name=hill", "-c", "user.email=hill@localhost", *command], capture_output=True, text=True)


def snapshot(note):
    """The state that is measured, as a commit: the side's tree (the Python of torch, the side's reusable pieces,
    for torch.vm the engine's sources and library) with its config.py."""
    repo = os.path.join(D, "tree")
    subprocess.run(["cp", config_path, os.path.join(repo, "hill_config.py")], check=True)
    if not os.path.isdir(os.path.join(repo, ".git")):
        git(repo, "init", "-q")
        with open(os.path.join(repo, ".gitignore"), "a") as f:
            f.write("__pycache__/\n*.pyc\ntarget/\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", note)
    sha = git(repo, "rev-parse", "HEAD").stdout.strip()
    first = git(repo, "rev-list", "--max-parents=0", "HEAD").stdout.split()[0]
    changed = [f for f in git(repo, "diff", "--name-only", first, "HEAD").stdout.split("\n") if f]
    return sha, changed


def machine():
    """The 1-minute load, the GPU's utilization and memory in use, and the processes that have memory on it."""
    seen = {"load1": os.getloadavg()[0]}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        seen["gpu_util_pct"], seen["gpu_mem_mib"] = float(gpu[0]), float(gpu[1])
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip()
        seen["gpu_others"] = [[int(v) for v in line.split(",")] for line in apps.split("\n") if line.strip()]
    except Exception as e:
        seen["gpu_error"] = f"{type(e).__name__}: {e}"[:200]
    return seen


def throttled_s():
    """CPU-seconds the container has been throttled for so far."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def cores_of(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def busy(window=1.0):
    """{pid: (share of a core used in WINDOW seconds, the core it was last on)} for every process but this one."""
    def look():
        seen = {}
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == os.getpid():
                continue
            try:
                fields = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
                seen[int(name)] = (int(fields[11]) + int(fields[12]), int(fields[36]))
            except (OSError, IndexError, ValueError):
                pass
        return seen
    a = look()
    time.sleep(window)
    b = look()
    hz = os.sysconf("SC_CLK_TCK")
    return {pid: ((ticks - a[pid][0]) / hz / window, core) for pid, (ticks, core) in b.items() if pid in a}


def command_of(pid):
    try:
        return open(f"/proc/{pid}/cmdline").read().replace("\0", " ").strip()[:160]
    except OSError:
        return ""


def strays_now():
    """What should not be there while this holds the machine's GPU lock exclusively: processes with memory on the
    GPU, and processes that used more than half a core in a look of one second and were last on a timing core."""
    timed = cores_of(CORES)
    found = {pid: {"pid": pid, "what": f"busy on timing core {core} ({share:.1f} of a core)", "command": command_of(pid)}
             for pid, (share, core) in busy().items() if core in timed and share > 0.5}
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for line in apps.split("\n"):
            if line.strip():
                pid, mib = (int(v) for v in line.split(","))
                found[pid] = {"pid": pid, "what": f"{mib} MiB on the GPU" + (", " + found[pid]["what"] if pid in found else ""), "command": command_of(pid)}
    except Exception:
        pass
    return found


def strays(limit=60.0):
    """The strays that are there in two looks five seconds apart, after waiting up to LIMIT seconds for them to go."""
    t0 = time.time()
    while True:
        first = strays_now()
        if not first:
            return []
        time.sleep(5)
        second = strays_now()
        stay = [second[pid] for pid in second if pid in first]
        if not stay or time.time() - t0 > limit:
            return stay


def wait_until_quiet(limit=240.0, window=3.0, allowed=0.2):
    """Waits until the container is not being throttled (less than ALLOWED CPU-seconds in a look of WINDOW seconds),
    for at most LIMIT seconds. Returns the seconds waited and whether it was quiet at the end (None: not known)."""
    t0 = time.time()
    while True:
        a = throttled_s()
        if a is None:
            return 0.0, None
        time.sleep(window)
        if throttled_s() - a <= allowed:
            return time.time() - t0 - window, True
        if time.time() - t0 > limit:
            return time.time() - t0, False


def one_process(i, stamp, probes):
    """One process of bench.py, holding the machine's GPU lock exclusively for exactly as long as it runs."""
    out = os.path.join(D, "out", f"{stamp}_{i}.json")
    command = ["taskset", "-c", CORES, "python3", "-I", f"{H}/tools/guard.py", "64", str(int(args.limit)),
               f"{ENV}/python", os.path.join(T, "bench.py"), "--config", config_path, "--out", out]
    if probes:
        command.append("--probes")
    quiet_wait, quiet = wait_until_quiet(limit=45.0 if os.environ.get("HILL_DRY_PROCESSES") else 240.0)
    shared = os.open(SHARED_LOCK, os.O_RDONLY)
    t0 = time.time()
    # The machine's protocol for a timed job (/home/dev/local/cfgloop/r28/gpu_excl.sh): while this waits for the
    # lock it keeps a file in gpu_want/, which makes untimed jobs started through gpu_shared.sh wait, so that the
    # shared holders drain and this gets its turn (flock gives a waiting exclusive request no priority).
    want = os.path.join(WANT, f"{os.getpid()}_{i}")
    try:
        os.makedirs(WANT, exist_ok=True)
        open(want, "w").close()
    except OSError:
        want = None
    try:
        fcntl.flock(shared, fcntl.LOCK_EX)
    finally:
        if want and os.path.exists(want):
            os.remove(want)
    waited = time.time() - t0
    stray = strays()
    for one in stray:
        print(f"  STRAY while this has the GPU to itself: pid {one['pid']}: {one['what']}: {one['command']}", flush=True)
    before = machine()
    throttled_before = throttled_s()
    try:
        with open(out.replace(".json", ".log"), "w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=D)
            try:
                code = process.wait(timeout=args.limit + 60)  # guard.py stops the whole of it at the limit
            except subprocess.TimeoutExpired:
                process.terminate()  # guard.py then stops the command's whole session
                process.wait()
                code = "timeout"
            if code == 124:
                code = "timeout"
        after = machine()
    finally:
        fcntl.flock(shared, fcntl.LOCK_UN)
        os.close(shared)
    run = json.load(open(out)) if os.path.exists(out) else {"failed": code, "log": out.replace(".json", ".log")}
    seconds = time.time() - t0 - waited
    throttled = throttled_s() - throttled_before if throttled_before is not None else None
    run["machine"] = {"strays": stray, "shared_lock_wait_s": waited, "before": before, "after": after, "seconds": seconds, "quiet_wait_s": quiet_wait, "quiet_at_start": quiet,
                      "cpu_throttled_s": throttled, "throttled_per_s": throttled / seconds if throttled is not None and seconds > 0 else None}
    return run


def spread(values):
    return (max(values) - min(values)) / statistics.median(values)


thrown = []


def kept_process(i, stamp, probes):
    """one_process, again while the container's throttle counter moved during what the process timed."""
    while True:
        run = one_process(f"{i}" + ("" if not thrown else f"r{len(thrown)}"), stamp, probes)
        moved = run.get("throttled_while_timing_s")
        if "qps" in run and moved is not None and moved > ALLOWED_THROTTLE_S and len(thrown) < MAX_THROWN:
            thrown.append({"process": i, "qps": run["qps"], "qps_unsynced": run.get("qps_unsynced"), "eager_qps": run.get("eager_qps"), "throttled_while_timing_s": moved})
            print(f"  process {i}: the container was throttled for {moved:.2f} CPU-seconds while it timed ({run['qps']:.0f} {unit}): thrown away, run again", flush=True)
            continue
        return run


lock = open(os.path.join(H, "gpu.lock"), "w")
t0 = time.time()
fcntl.flock(lock, fcntl.LOCK_EX)
waited = time.time() - t0
sha, changed = snapshot(args.official) if args.official and side != "base" else (None, None)
stamp = time.strftime("%m%d_%H%M%S", time.gmtime())
runs, n = [], (int(os.environ.get("HILL_DRY_PROCESSES") or 3) if args.official else 1)  # HILL_DRY_PROCESSES=2: a dry run of the harness, never a climb's row
t1 = time.time()
for i in range(n):
    if i and args.give_way:
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(args.give_way)
        fcntl.flock(lock, fcntl.LOCK_EX)
    runs.append(kept_process(i, stamp, args.probes or (bool(args.official) and i == n - 1)))
if args.official and all("qps" in r for r in runs) and spread([r["qps"] for r in runs]) > 0.05:
    for i in range(n, n + 2):
        runs.append(kept_process(i, stamp, False))
    n += 2
held = time.time() - t1
fcntl.flock(lock, fcntl.LOCK_UN)

good = [r for r in runs if "qps" in r]
row = {
    "time": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task, "side": side, "unit": unit,
    "kind": "official" if args.official else "quick", "note": args.official or "",
    "qps": statistics.median(r["qps"] for r in good) if len(good) == n else None,
    "qps_runs": [r.get("qps") for r in runs], "n": n,
    "spread": spread([r["qps"] for r in good]) if len(good) == n else None,
    "eager_qps": statistics.median(r["eager_qps"] for r in good) if good else None,
    "eager_qps_runs": [r.get("eager_qps") for r in runs],
    "qps_unsynced": statistics.median(r["qps_unsynced"] for r in good) if len(good) == n else None,
    "qps_unsynced_runs": [r.get("qps_unsynced") for r in runs],
    "spread_unsynced": spread([r["qps_unsynced"] for r in good]) if len(good) == n else None,
    "eager_qps_unsynced": statistics.median(r["eager_qps_unsynced"] for r in good) if good else None,
    "eager_qps_unsynced_runs": [r.get("eager_qps_unsynced") for r in runs],
    "unsynced_ok": len(good) == n and all(r["unsynced_ok"] for r in good),
    "unsynced_results_checked": [r.get("unsynced_results_checked") for r in runs], "unsynced_results_right": [r.get("unsynced_results_right") for r in runs],
    "accuracy_ok": len(good) == n and all(r["accuracy_ok"] for r in good),
    "error_over_eager_error": max((r["error_over_eager_error"] for r in good if r.get("error_over_eager_error") is not None), default=None),
    "probes": next((r["probes"] for r in good if "probes" in r), None),
    "probes_required": next((r["probes_required"] for r in good if "probes_required" in r), None),
    "warmup_s": [r.get("warmup_s") for r in runs], "first_call_s": [r.get("first_call_s") for r in runs],
    "sha": sha, "changed": changed, "lock_wait_s": waited, "held_s": held,
    "load1": [r["machine"]["before"]["load1"] for r in runs],
    "load1_after": [r["machine"]["after"]["load1"] for r in runs],
    "shared_lock_wait_s": [r["machine"]["shared_lock_wait_s"] for r in runs],
    "gpu_others": [r["machine"]["before"].get("gpu_others") for r in runs],
    "gpu_others_after": [r["machine"]["after"].get("gpu_others") for r in runs],
    "gpu_util_before_pct": [r["machine"]["before"].get("gpu_util_pct") for r in runs],
    "quiet_wait_s": [r["machine"]["quiet_wait_s"] for r in runs], "cpu_throttled_s": [r["machine"]["cpu_throttled_s"] for r in runs],
    "throttled_per_s": [r["machine"]["throttled_per_s"] for r in runs],
    "throttled_while_timing_s": [r.get("throttled_while_timing_s") for r in runs], "thrown_away": thrown,
    "strays": [r["machine"]["strays"] for r in runs],
    "cores": CORES, "torch": next((r["torch"] for r in good), None),
    "extra": next((r["extra"] for r in good if "extra" in r), None),
    "failed": [r for r in runs if "qps" not in r],
}
if os.environ.get("HILL_DRY_PROCESSES"):
    row["dry_run"] = True
if side == "base":
    row["name"], row["config"] = args.name, config_path
# Disturbed: a process that was kept although the container was throttled while it timed (the four repeats were
# used up), or the container was over its quota for a good part of at least half of the processes.
row["disturbed"] = bool(any(row["strays"]) or any((v or 0) > ALLOWED_THROTTLE_S for v in row["throttled_while_timing_s"])
                        or 2 * sum((v or 0) > 0.2 for v in row["throttled_per_s"]) >= len(row["throttled_per_s"]))
probes = row["probes"] or {}
required = row["probes_required"] or []
row["probes_failed"] = [k for k in required if probes.get(k) is not True]
row["eligible"] = bool(args.official and row["accuracy_ok"] and row["qps"] and row["probes"] is not None and not row["probes_failed"])
with open(os.path.join(D, "log.jsonl"), "a") as f:
    f.write(json.dumps(row) + "\n")

print(f"{row['kind']} measurement of {task} {args.name or side}: " + (f"{row['qps']:.0f} {unit}" if row["qps"] else "FAILED"),
      f"(runs: {', '.join(f'{q:.0f}' if q else 'failed' for q in row['qps_runs'])}; eager {row['eager_qps'] or 0:.0f})")
print("  without a synchronization after every call: " + (f"{row['qps_unsynced']:.0f} {unit}" if row["qps_unsynced"] else "FAILED"),
      f"(runs: {', '.join(f'{q:.0f}' if q else 'failed' for q in row['qps_unsynced_runs'])}; eager {row['eager_qps_unsynced'] or 0:.0f});"
      f" results kept until the block's synchronization and right: {row['unsynced_ok']}")
print(f"  results right: {row['accuracy_ok']}" + (f" (error against the wider precision over eager's: {row['error_over_eager_error']})" if row["error_over_eager_error"] is not None else ""))
print(f"  machine: load {', '.join(f'{v:.0f}' for v in row['load1'])}; waited for the machine's GPU lock {sum(row['shared_lock_wait_s']):.0f} s;"
      f" other processes with memory on the GPU: {max((len(g or []) for g in row['gpu_others']), default=0)}; processes thrown away for throttling: {len(thrown)}")
if any(row["strays"]):
    print("  DISTURBED BY STRAYS: other processes were on the timing cores or the GPU when a process of this started (named above): the number may be too low. Measure again when they are gone.")
elif row["disturbed"]:
    print("  DISTURBED: the machine was over its CPU quota while this timed (CPU-seconds throttled while timing, per process: "
          + ", ".join(f"{v or 0:.2f}" for v in row["throttled_while_timing_s"]) + "): the number is too low. Measure again.")
if row["probes"] is not None:
    print(f"  probes: {json.dumps(row['probes'])}")
    if row["probes_failed"]:
        print(f"  PROBES FAILED: {', '.join(row['probes_failed'])}")
for r in row["failed"]:
    print(f"  a run failed ({r['failed']}): see {r['log']}")
if args.official and side != "base":
    print(f"  counts as a result: {row['eligible']}; files changed since the start: {len(changed)}; snapshot {sha[:10]}")
    rows = [json.loads(line) for line in open(os.path.join(D, "log.jsonl"))]
    best = max((r for r in rows if r.get("eligible")), key=lambda r: r["qps"], default=None)
    if best:
        print(f"  best so far: {best['qps']:.0f} {unit} ({best['note']})")
if deadline:
    print(f"  time left: {max(0, deadline - time.time()) / 60:.0f} min")
