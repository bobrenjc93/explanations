#!/usr/bin/env python3
"""measure.py SIDE [--official NOTE] [--probes]: the throughput of SIDE's (tc or vm) current state.
measure.py base --name NAME --config FILE [--boot DIR]: a reference measurement on an unchanged tree (base/log.jsonl).

Without --official: one process of bench.py, nothing recorded as a result (a quick look; logged as "quick").
With --official NOTE: the state is snapshotted, bench.py is run in three processes (the last with the probes),
and a row goes into SIDE/log.jsonl: the median of the three, whether the results were right, which files
differ from the start. If the three differ by more than 5% of their median, two more processes are run and the
row is the median of five. The official rows are the result of the experiment. Before each process it waits (up to
four minutes) until the container is not being throttled for CPU, and it records the CPU-seconds throttled during
each process: a row with a process that was throttled is marked "disturbed" (its number is too low).

Two locks. /home/dev/local/hill3/gpu.lock is held for the whole measurement: one GPU job at a time over both
sides. The machine's GPU is also used by test jobs of other work, which hold
/home/dev/local/cfgloop/r28/gpu_timed.lock shared; each timed process here holds that lock exclusively, for
exactly as long as it runs, and gives it back between processes. Every process is pinned to cores 0-15 and
records the machine's 1-minute load and what else had memory on the GPU when it started and ended.
Not to be changed by either side."""
import argparse, fcntl, json, os, statistics, subprocess, sys, time

H = "/home/dev/local/hill3"
ENV = "/home/dev/local/g/pytorch-env/bin"
SHARED_LOCK = "/home/dev/local/cfgloop/r28/gpu_timed.lock"
CORES = "0-15"
parser = argparse.ArgumentParser()
parser.add_argument("side", choices=("tc", "vm", "base"))
parser.add_argument("--official", metavar="NOTE")
parser.add_argument("--probes", action="store_true")
parser.add_argument("--name", help="base only: the name of the configuration")
parser.add_argument("--config", help="base only: the configuration file")
parser.add_argument("--boot", help="base only: the directory whose sitecustomize.py selects the tree")
parser.add_argument("--foreign-tree", action="store_true", help="base only: the tree is somebody else's build, read in place: Python writes no bytecode into it")
args = parser.parse_args()
side, D = args.side, os.path.join(H, args.side)
if side == "base":
    if not (args.name and args.config):
        sys.exit("measure: base needs --name and --config")
    args.official = args.official or args.name
    config_path = os.path.abspath(args.config)
    boot = os.path.abspath(args.boot or os.path.join(D, "boot"))
else:
    config_path, boot = os.path.join(D, "config.py"), os.path.join(D, "boot")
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
if args.foreign_tree:
    env["PYTHONDONTWRITEBYTECODE"] = "1"
os.makedirs(os.path.join(D, "out"), exist_ok=True)


def git(repo, *command):
    return subprocess.run(["git", "-C", repo, "-c", "user.name=hill", "-c", "user.email=hill@localhost", *command], capture_output=True, text=True)


def snapshot(note):
    """The state that is measured, as a commit: the side's tree (the Python of torch) with its config.py."""
    repo = os.path.join(H, side, "tree")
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
    """CPU-seconds the container has been throttled for so far. Its quota is 36 CPUs; when everything running in
    it wants more, every process in it is slowed, also one on cores that nothing else uses."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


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
    command = ["taskset", "-c", CORES, "python3", "-I", "/home/dev/local/cfgloop/guard/safe_run.py", "64",
               f"{ENV}/python", os.path.join(H, "bench.py"), "--config", config_path, "--out", out]
    if probes:
        command.append("--probes")
    quiet_wait, quiet = wait_until_quiet()
    shared = os.open(SHARED_LOCK, os.O_RDONLY)
    t0 = time.time()
    fcntl.flock(shared, fcntl.LOCK_EX)
    waited = time.time() - t0
    before = machine()
    throttled_before = throttled_s()
    try:
        with open(out.replace(".json", ".log"), "w") as log:
            try:
                code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1500, cwd=D).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        after = machine()
    finally:
        fcntl.flock(shared, fcntl.LOCK_UN)
        os.close(shared)
    run = json.load(open(out)) if os.path.exists(out) else {"failed": code, "log": out.replace(".json", ".log")}
    seconds = time.time() - t0 - waited
    throttled = throttled_s() - throttled_before if throttled_before is not None else None
    run["machine"] = {"shared_lock_wait_s": waited, "before": before, "after": after, "seconds": seconds, "quiet_wait_s": quiet_wait, "quiet_at_start": quiet,
                      "cpu_throttled_s": throttled, "throttled_per_s": throttled / seconds if throttled is not None and seconds > 0 else None}
    return run


def spread(values):
    return (max(values) - min(values)) / statistics.median(values)


lock = open(os.path.join(H, "gpu.lock"), "w")
t0 = time.time()
fcntl.flock(lock, fcntl.LOCK_EX)
waited = time.time() - t0
sha, changed = snapshot(args.official) if args.official and side != "base" else (None, None)
stamp = time.strftime("%m%d_%H%M%S", time.gmtime())
runs, n = [], 3 if args.official else 1
t1 = time.time()
for i in range(n):
    runs.append(one_process(i, stamp, args.probes or (bool(args.official) and i == n - 1)))
if args.official and all("qps" in r for r in runs) and spread([r["qps"] for r in runs]) > 0.05:
    for i in range(n, n + 2):
        runs.append(one_process(i, stamp, False))
    n += 2
held = time.time() - t1
fcntl.flock(lock, fcntl.LOCK_UN)

good = [r for r in runs if "qps" in r]
row = {
    "time": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "side": side,
    "kind": "official" if args.official else "quick", "note": args.official or "",
    "qps": statistics.median(r["qps"] for r in good) if len(good) == n else None,
    "qps_runs": [r.get("qps") for r in runs], "n": n,
    "spread": spread([r["qps"] for r in good]) if len(good) == n else None,
    "eager_qps": statistics.median(r["eager_qps"] for r in good) if good else None,
    "eager_qps_runs": [r.get("eager_qps") for r in runs],
    "accuracy_ok": len(good) == n and all(r["accuracy_ok"] for r in good),
    "error_over_eager_error": max((r["error_over_eager_error"] for r in good), default=None),
    "probes": next((r["probes"] for r in good if "probes" in r), None),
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
    "cores": CORES, "torch": next((r["torch"] for r in good), None),
    "failed": [r for r in runs if "qps" not in r],
}
if side == "base":
    row["name"], row["config"] = args.name, config_path
# Disturbed: the container was over its CPU quota for a good part of at least half of the processes (more than 0.2
# CPU-seconds throttled per second): such a process is slowed by the machine, and the median is then too low.
row["disturbed"] = 2 * sum((v or 0) > 0.2 for v in row["throttled_per_s"]) >= len(row["throttled_per_s"])
probes = row["probes"] or {}
row["eligible"] = bool(
    args.official and row["accuracy_ok"] and row["qps"]
    and probes.get("right_for_another_batch_size") is True and probes.get("right_afterwards") is True
    and probes.get("right_after_weight_restored") is True
)
with open(os.path.join(D, "log.jsonl"), "a") as f:
    f.write(json.dumps(row) + "\n")

print(f"{row['kind']} measurement of {args.name or side}: " + (f"{row['qps']:.0f} images/s" if row["qps"] else "FAILED"),
      f"(runs: {', '.join(f'{q:.0f}' if q else 'failed' for q in row['qps_runs'])}; eager {row['eager_qps'] or 0:.0f})")
print(f"  results right: {row['accuracy_ok']} (error against float64 over eager's: {row['error_over_eager_error']})")
print(f"  machine: load {', '.join(f'{v:.0f}' for v in row['load1'])}; waited for the machine's GPU lock {sum(row['shared_lock_wait_s']):.0f} s;"
      f" other processes with memory on the GPU: {max((len(g or []) for g in row['gpu_others']), default=0)}")
if row["disturbed"]:
    print("  DISTURBED: the machine was over its CPU quota while this ran (CPU-seconds throttled per second, per process: "
          + ", ".join(f"{v or 0:.2f}" for v in row["throttled_per_s"]) + "): the number is too low. Measure again.")
if row["probes"] is not None:
    print(f"  probes: {json.dumps(row['probes'])}")
for r in row["failed"]:
    print(f"  a run failed ({r['failed']}): see {r['log']}")
if args.official and side != "base":
    print(f"  counts as a result: {row['eligible']}; files changed since the start: {len(changed)}; snapshot {sha[:10]}")
    rows = [json.loads(line) for line in open(os.path.join(D, "log.jsonl"))]
    best = max((r for r in rows if r.get("eligible")), key=lambda r: r["qps"], default=None)
    if best:
        print(f"  best so far: {best['qps']:.0f} images/s ({best['note']})")
if deadline:
    print(f"  time left: {max(0, deadline - time.time()) / 60:.0f} min")
