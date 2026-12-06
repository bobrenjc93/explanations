#!/usr/bin/env python3
"""measure.py TASK SIDE [--official NOTE] [--probes]: the throughput of SIDE's (tc or vm) state on TASK.
(New in hill9: NOTE is refused at hand-in when it cannot be the explanation the report publishes: under 80
characters, or with a local path in it. And (9c) BEFORE EVERY TIMED BLOCK THE HARNESS CREATES AND RELEASES AN IDLE
CUDA CONTEXT, for both sides alike, so that no measurement depends on which other process happened to start: every
timed process, between its `ready` and its first take, is kept awake (tools/hill_gate.py: "awake") while
tools/idle_context.py makes a bare context in a helper process, holds it 0.2 s, lets it go and waits a second. A
process that replays recorded CUDA graphs is 5.7 to 5.9% slow from its last build until a context is next created
on the device; in hill8 some other job happened to do it. The helper is the row's field `idle_context` (one
record per process): it is not a stray and not a disturbance. Nothing else of what is measured, or how, changed.)
measure.py TASK base --name NAME --config FILE [--boot DIR]: a reference measurement on an unchanged tree.
measure.py TASK eager [--again]: the task's eager reference (TASK/eager.json; --again: TASK/eager_after.json).
Changed from hill6: it held gpu.lock for the whole measurement (426 s on average, 179 s of them waiting for the
machine's lock); now a measurement is three jobs of the queue (tools/gpuq.py) and holds the GPU alone only to time.

An official measurement, in order:
  hand-in   the side's one place is taken (refused at once when the side has a job in the queue), `handed_time` is
            now, the state is snapshotted (a commit of the side's tree with its config.py) and re-created as a tree of
            its own (TASK/SIDE/states/STAMP_SHA): THAT tree is measured, so the side may go on working at once.
            (hill6 took the snapshot when its turn came and ran on the live tree.)
  prepare   an UNTIMED job (the GPU shared with other untimed jobs; THE SIDE'S OWN CORES, hill7: the timing cores):
            three processes of TASK/bench.py --phase timed start, load the model, compile, warm up, and stand still
            (tools/hill_gate.py).
  timed     a TIMED job (alone on the GPU, at most 90 s; hill11: or the task's "timed_limit_s" of tasks.json):
            the processes are moved onto the timing cores (every
            thread of each), one look at the machine, then each process in turn
            settles and times both throughputs (a "take"); a take during which the container was over its CPU quota
            is thrown away and taken again by the same process. If the three differ by more than 5%: two more
            processes (prepare, timed again), the median of five.
  checks    an UNTIMED job (the side's own cores): one process of bench.py --phase checks --probes: the results
            against eager, before and after as many calls as were timed, in both forms, and the probes.
The row then goes into TASK/SIDE/log.jsonl. What it holds differently from hill6: `handed_time`; `alone_s` (GPU
time alone) and per job its ticket, its wait in the queue and for the machine's lock (`queue`); eager's throughput
is the task's reference (TASK/eager.json, taken once before the start), not this row's own; accuracy and probes
come from ONE process that was not timed (`check_qps` is its speed, on a shared GPU: not a result); no
`lock_wait_s`, `held_s`. Without --official: a quick look, one process, the LIVE tree as it is when its turn comes,
prepare and timed only (--probes adds the checks); recorded as "quick".

Limits (seconds of GPU time, known at hand-in; at the limit the job is killed and the row says so): prepare 450
for an official (hill7: 300) and 300 for a quick look, timed 90 (45 for a quick look), checks 300. New in hill11: a
task of tasks.json may name "timed_limit_s" (an official's timed job in a climb, in place of 90), "take_needs_s"
(what a take needs left in the timed place, in place of the settling's cap + two boxes = 20) and "checks_limit_s"
(the checks job in a climb, in place of 300): `seq2seq` has 135, 30 and 420, because a call there takes 0.37 s as
written and a form is at least two blocks of 8 calls, so that a take is 23 to 30 s there, and the checks job of the
program as written took 281 of the 300 s (work_setup/start11/13_timed_limit.py has the measurements). While no task is
climbing (start rows, references): 900, 600, 900, and
a take times all its blocks (in a climb a form is cut at 6 s, at least two blocks: `timed_blocks` says how many).
A measurement handed in before the deadline is measured, whenever its turn comes; after the deadline it is refused.
HILL_DRY=1: a dry run (tools/dry_bench.py in place of bench.py, no GPU, no nvidia-smi; see tools/gpuq.py).
Not to be changed by either side."""
import argparse, ctypes, json, os, re, signal, statistics, subprocess, sys, time

sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{H}/tools")
import gpuq, idle_context

R, DRY = gpuq.ROOT, gpuq.DRY  # where the tasks' directories are: the harness's own, or a dry run's under work_dry/
ENV = "/home/dev/local/g/pytorch-env/bin"
ALL_CORES = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{H}/cores.json"))
CORES = ALL_CORES["timed"]
TASKS = json.load(open(f"{H}/tasks.json"))
UNIT = {task: v["unit"] for task, v in TASKS.items()}
ALLOWED_THROTTLE_S = 0.05  # CPU-seconds of throttling during a take: more, and it is thrown away
# The machine's own rule is stricter and holds too: a timing counts only if `nr_throttled` of /sys/fs/cgroup/cpu.stat
# did not move while it timed (bench.py records `nr_throttled_while_timing`): a take in which it moved is thrown away.
MAX_THROWN = 4
parser = argparse.ArgumentParser()
parser.add_argument("task", choices=tuple(UNIT))
parser.add_argument("side", choices=("tc", "vm", "base", "eager"))
parser.add_argument("--official", metavar="NOTE")
parser.add_argument("--probes", action="store_true")
parser.add_argument("--again", action="store_true", help="eager only: the reference after the deadline (TASK/eager_after.json)")
parser.add_argument("--name", help="base only: the name of the configuration")
parser.add_argument("--config", help="base only: the configuration file")
parser.add_argument("--boot", help="base only: the directory whose sitecustomize.py selects the tree")
parser.add_argument("--foreign-tree", action="store_true", help="base only: the tree is somebody else's build, read in place: Python writes no bytecode into it")
parser.add_argument("--cores", help="base only: other cores than the timing cores of cores.json")
parser.add_argument("--keep-chunks", action="store_true", help="base only: this measurement's processes keep freed chunks of the frame stack (as the file KEEP_CHUNKS makes every measurement do)")
args = parser.parse_args()
task, side = args.task, args.side
T, unit = os.path.join(R, task), UNIT[task]
D = os.path.join(T, side)
if side == "base":
    if not (args.name and args.config):
        sys.exit("measure: base needs --name and --config")
    args.official = args.official or args.name
    config_path = os.path.abspath(args.config)
    boot = os.path.abspath(args.boot or os.path.join(D, "boot"))
    CORES = args.cores or CORES
elif side == "eager":
    # Eager on the UNTOUCHED tree: the tree of tc's start row (its state, re-created at hand-in) when there is one,
    # or tc's tree itself, which nobody has changed before the start.
    states = os.path.join(T, "tc", "states")
    first = sorted(d for d in os.listdir(states) if d.endswith(".boot")) if os.path.isdir(states) else []
    config_path, boot = None, os.path.abspath(args.boot) if args.boot else os.path.join(states, first[0]) if first else os.path.join(T, "tc", "boot")
else:
    config_path, boot = os.path.join(D, "config.py"), os.path.join(D, "boot")
now = time.time()
deadline = None
if os.path.exists(os.path.join(D, "deadline")):
    deadline = float(open(os.path.join(D, "deadline")).read())
if args.official and deadline and now > deadline:
    sys.exit("measure: the deadline has passed; no more official measurements.")
# THE NOTE of an official measurement is published as written: the report shows, behind every jump of a side's best
# throughput, the note of the row that made it (RULES.md, "Measuring"). New in hill9: a note that cannot be an
# explanation is refused HERE, at hand-in, before anything is snapshotted or waits: shorter than 80 characters, or
# with a local path in it. Only a side's official rows of a task that has started: the start rows (tools/startrows.sh,
# before the start) carry the harness's own note, and a quick look has none.
NOTE_MIN = 80
NOTE_PATH = re.compile(r"""(?:^|[\s"'`(\[=:,;])((?:/(?:home|tmp|usr|var|opt|mnt|root|data|proc|sys|dev|etc|srv|run)/|~/)[^\s"'`)\]]*)""")
if args.official and side in ("tc", "vm") and os.path.exists(os.path.join(T, "start_time")):
    note = " ".join(args.official.split())
    found = NOTE_PATH.search(note)
    if len(note) < NOTE_MIN or found:
        why = (f"it is {len(note)} characters; an explanation is at least {NOTE_MIN}" if len(note) < NOTE_MIN else
               f"it holds a local path (`{found.group(1)[:60]}`): name the thing, not where it lies on this machine")
        sys.exit(f"measure: REFUSED, nothing was handed in (your place in the queue is free): the note of an official measurement is PUBLISHED AS WRITTEN "
                 f"behind the jump it makes in the report, and yours cannot be: {why}. The note must EXPLAIN the optimization in two or three plain "
                 "sentences: what was changed, and why that makes the step faster (the mechanism, with the number you measured if you have one). "
                 "Not a label, not a file list, no local paths. Hand the same state in again with such a note. (A quick look needs no note.)")


def climbing():
    """Whether a task of the experiment is between its start and its deadline: then the short limits hold."""
    for t in TASKS:
        try:
            start = float(open(os.path.join(R, t, "start_time")).read())
        except (OSError, ValueError):
            continue
        if start <= time.time() <= start + 10800:
            return True
    return False


CLIMB = climbing()
LIMIT = {"prepare": 300.0, "timed": float(TASKS[task].get("timed_limit_s", 90)) if args.official or side == "eager" else 45.0, "checks": float(TASKS[task].get("checks_limit_s", 300)), "eager": 300.0} if CLIMB else {"prepare": 900.0, "timed": 600.0, "checks": 900.0, "eager": 900.0}
TAKE = {"box_s": 6.0, "settle_cap_s": 8.0} if CLIMB else {"box_s": 60.0, "settle_cap_s": 30.0}
TAKE_NEEDS = TAKE["settle_cap_s"] + 2 * TAKE["box_s"]  # a take is not started with less than this left in the timed place
if CLIMB and "take_needs_s" in TASKS[task]:  # a task whose calls are long (a form is at least two blocks of calls, whatever the box)
    TAKE_NEEDS = float(TASKS[task]["take_needs_s"])
# PREPARE ON THE SIDE'S OWN CORES (new in hill8, from what the seventh climb showed: three processes of an official
# were built side by side on the eight timing cores, which every other side's prepare and checks shared at that
# moment: torch.vm's decoding loop needed 189 to 283 s of the 300). A side's processes are prepared, and its checks
# process runs, on the side's own six cores; when their timed job has the GPU they are moved onto the timing cores
# (every thread of each, and what they started), and they settle there before a take. An official's prepare has
# 450 s in a climb; a quick look's stays 300 s. The same for both sides, and no side can change either: the limit is
# a constant, and only the preparer's file PREP_ON_TIMING_CORES (in this directory) gives hill7's way again, for
# every measurement (a row shows which: `prepare_cores`).
PREP_OWN = side in ("tc", "vm") and not DRY and not os.path.exists(f"{H}/PREP_ON_TIMING_CORES")
PREP_CORES = ALL_CORES[task][side] if PREP_OWN else CORES
if CLIMB:  # outside a climb the long limits stay
    LIMIT["prepare"] = 450.0 if args.official else 300.0

env = dict(os.environ)
env["PATH"] = f"{ENV}:{os.path.expanduser('~/.cargo/bin')}:{env['PATH']}"
env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(D, "cache" if side != "base" else f"cache_{args.name}")
env.pop("CUDA_VISIBLE_DEVICES", None)
env["HF_HUB_OFFLINE"], env["TRANSFORMERS_OFFLINE"] = "1", "1"
env["NCCL_SOCKET_IFNAME"], env["NCCL_DEBUG"] = "lo", "WARN"  # a process group of one rank (task train): as `run` sets them
# The profile (tools/putprof.sh) is switched on by a variable on a command of `run`; never inside a measurement:
# its variables are taken out and its hook is told to stay out (an official row's own boot directory has no hook).
for name in [k for k in env if k.startswith("TORCH_") and "PROF" in k]:
    env.pop(name)
env["HILL_NO_PROF"] = "1"
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    env.pop(name, None)
if args.foreign_tree:
    env["PYTHONDONTWRITEBYTECODE"] = "1"
# The frame-stack accident of CPython 3.12 (TASK/bench.py says what it is): every take counts the chunks its calls
# asked for; when the preparer has made the file KEEP_CHUNKS, every process of every measurement keeps freed chunks.
env.pop("HILL_KEEP_CHUNKS", None)
if os.path.exists(f"{H}/KEEP_CHUNKS") or (args.keep_chunks and side == "base"):
    env["HILL_KEEP_CHUNKS"] = "1"
CHUNK_MS, CHUNKS_SHARE = 0.010, 0.02  # a chunk mapped and unmapped costs about 10 microseconds; a row says so when that is over 2% of a call
if DRY:
    env["CUDA_VISIBLE_DEVICES"] = ""  # nothing of a dry run can reach the GPU
os.makedirs(os.path.join(D, "out"), exist_ok=True)
if not DRY and side in ("tc", "vm"):
    try:  # this command and what waits with it (the queue's script, the holder): on the side's own cores, not the timing cores
        os.sched_setaffinity(0, set().union(*(range(int(a), int(b or a) + 1) for a, _, b in (part.partition("-") for part in ALL_CORES[task][side].split(",")))))
    except (OSError, ValueError, KeyError):
        pass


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


def materialize(sha, stamp):
    """The snapshot as a tree of its own (as the checks after the deadline re-create it: TASK/tools/mktree.py), a
    directory whose sitecustomize.py selects it, and its configuration (one that names the side's live tree is
    copied with the state's tree in its place)."""
    live, state = os.path.join(D, "tree"), os.path.join(D, "states", f"{stamp}_{sha[:10]}")
    os.makedirs(state)
    archive = subprocess.Popen(["git", "-C", live, "archive", sha], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", state], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        sys.exit(f"measure: the snapshot {sha[:10]} could not be re-created in {state}")
    config = os.path.join(state, "hill_config.py")
    text = open(config).read()
    if live in text:
        config = os.path.join(state, "hill_config_state.py")
        with open(config, "w") as f:
            f.write(text.replace(live, state))
    os.makedirs(state + ".boot")
    with open(os.path.join(state + ".boot", "sitecustomize.py"), "w") as f:
        f.write('import sys\nsys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]\n' f'sys.path.insert(0, "{state}")\n')
    return state, config, state + ".boot"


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


def siblings_of(cores):
    """{hyperthread: the timing core it shares a physical core with}, for the hyperthreads that are not timing cores
    themselves (this machine: core N and N + 96). A process busy there takes half of a timing core's physical core."""
    out = {}
    for core in cores:
        try:
            for other in cores_of(open(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list").read().strip()):
                if other not in cores:
                    out[other] = core
        except (OSError, ValueError):
            pass
    return out


def stat_of(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def stopped(pid):
    fields = stat_of(pid)
    return bool(fields) and fields[0] in ("T", "t")


def busy(window=1.0):
    """{pid: (share of a core used in WINDOW seconds, the core it was last on)} for every process but this one."""
    def look():
        seen = {}
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == os.getpid():
                continue
            fields = stat_of(name)
            try:
                seen[int(name)] = (int(fields[11]) + int(fields[12]), int(fields[36]))
            except (TypeError, IndexError, ValueError):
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


def gpu_apps():
    """[pid, MiB] of the processes with memory on the GPU: those that can run, those that stand still (a
    measurement's prepared processes between its places are stopped: they hold memory and compute nothing), and
    those whose pid is not a process of this container (not known here: recorded, not judged)."""
    running, parked, unknown = [], [], []
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    for line in apps.split("\n"):
        if line.strip():
            pid, mib = (int(v) for v in line.split(","))
            (unknown if stat_of(pid) is None else parked if stopped(pid) else running).append([pid, mib])
    return running, parked, unknown


def look_at_machine():
    """Once at the start of a timed place, this job alone on the GPU by the locks: the load, what else can run on
    the GPU or is busy on a timing core (strays: there in two looks three seconds apart), the container's throttling."""
    seen = {"load1": os.getloadavg()[0], "strays": []}
    if DRY:
        return seen
    def strays_now():
        timed = cores_of(CORES)
        twins = siblings_of(timed)
        found = {pid: {"pid": pid, "what": (f"busy on timing core {core}" if core in timed else f"busy on core {core}, the hyperthread of timing core {twins[core]}") + f" ({share:.1f} of a core)", "command": command_of(pid)}
                 for pid, (share, core) in busy().items() if (core in timed or core in twins) and share > 0.5}
        try:
            running, parked, unknown = gpu_apps()
            seen["gpu_parked"], seen["gpu_unknown"] = parked, unknown
            for pid, mib in running:
                found[pid] = {"pid": pid, "what": f"{mib} MiB on the GPU, not stopped" + (", " + found[pid]["what"] if pid in found else ""), "command": command_of(pid)}
        except Exception as e:
            seen["gpu_error"] = f"{type(e).__name__}: {e}"[:200]
        return found
    before = throttled_s()
    first = strays_now()
    if first:
        time.sleep(3)
        second = strays_now()
        seen["strays"] = [second[pid] for pid in second if pid in first]
    seen["throttled_in_look_s"] = None if before is None else throttled_s() - before
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        seen["gpu_util_pct"], seen["gpu_mem_mib"] = float(gpu[0]), float(gpu[1])
    except Exception as e:
        seen["gpu_error"] = f"{type(e).__name__}: {e}"[:200]
    for one in seen["strays"]:
        print(f"  STRAY while this has the GPU to itself: pid {one['pid']}: {one['what']}: {one['command']}", flush=True)
    return seen


def with_measure():
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG (kept across exec: taskset, the guard)


def stop_measure(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


for s_ in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(s_, stop_measure)


class Process:
    """One process of bench.py (dry: tools/dry_bench.py). PARKED: it stands still between places and carries the
    side's park mark; otherwise it carries the place's ticket and is killed when the place ends."""

    def __init__(self, i, phase, place, stamp, config, boot_dir, probes=False, parked=True):
        self.i, self.phase, self.take, self.takes, self.failed, self.thrown = i, phase, None, 0, None, None
        self.out = os.path.join(D, "out", f"{stamp}_{i}.json")
        self.log, self.gate = self.out.replace(".json", ".log"), self.out.replace(".json", ".gate")
        tail = ["--phase", phase, "--out", self.out] + (["--config", config] if config else []) + (["--gate", self.gate] if parked else []) + (["--probes"] if probes else [])
        if DRY:
            command = [sys.executable, "-I", f"{H}/tools/dry_bench.py", *tail]
        else:  # the guard's own time limit is far away: the place's limit is what stops a process
            command = ["taskset", "-c", PREP_CORES if phase in ("timed", "checks") else CORES, "python3", "-I", f"{H}/tools/guard.py", "64", "14400", f"{ENV}/python", os.path.join(T, "bench.py"), *tail]
        mine = dict(env, PYTHONPATH=boot_dir)
        if PREP_OWN and phase == "timed":
            # A process sizes its thread pools from the cores it starts on (six here) and keeps them after the move:
            # it is told the number of the timing cores, which is what a process started there took by itself.
            mine["OMP_NUM_THREADS"] = mine["MKL_NUM_THREADS"] = str(len(cores_of(CORES)))
        with open(self.log, "w") as log:  # with_measure: a process does not outlive this command, however it ends
            self.p = subprocess.Popen(command, env=place.mark_parked(mine) if parked else place.mark_job(mine), stdout=log, stderr=subprocess.STDOUT, cwd=D, start_new_session=True,
                                      preexec_fn=with_measure)

    def pid(self):
        try:
            return int(open(os.path.join(self.gate, "pid")).read())
        except (OSError, ValueError):
            return None

    def said(self, name):
        return gpuq.read_json(os.path.join(self.gate, name + ".json"))

    def dead(self):
        return self.p.poll() is not None

    def go(self, word):
        gpuq.write_json(os.path.join(self.gate, "go.json"), word)
        self.nudge()

    def nudge(self):
        """Continues the process if it stands still (its whole group: the compile workers too), and its guard (the
        end of a place stops everything that carries the side's park mark)."""
        for pid in {self.pid(), self.p.pid}:
            if pid and stopped(pid):
                try:
                    os.killpg(pid, signal.SIGCONT)
                except OSError:
                    pass

    def onto(self, spec):
        """Every thread of this process, of its guard and of what they started (their process groups), onto the
        cores SPEC. Returns how many threads were moved."""
        cores, groups, moved = cores_of(spec), {self.pid(), self.p.pid} - {None}, 0
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            fields = stat_of(name)
            try:
                if int(name) not in groups and int(fields[2]) not in groups:
                    continue
                for tid in os.listdir(f"/proc/{name}/task"):
                    os.sched_setaffinity(int(tid), cores)
                    moved += 1
            except (OSError, TypeError, IndexError, ValueError):
                pass
        return moved

    def kill(self):
        for pid in (self.pid(), self.p.pid):
            if pid:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    pass
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass

    def fail(self, why):
        self.failed = {"failed": why, "log": self.log}


def job_record(place, ended):
    return {"ticket": place.n, "kind": place.kind, "limit_s": place.limit, "what": place.what, "handed_time": place.handed, "ahead": place.ahead, "latest_start_s": place.latest,
            "queue_wait_s": ended.get("queue_wait_s"), "machine_wait_s": ended.get("machine_wait_s"), "gpu_s": ended.get("gpu_s"), "how": ended.get("how")}


def disturbed_take(take):
    """Whether the container was over its CPU quota while this take (or this run of eager) timed."""
    return (take.get("throttled_while_timing_s") or 0) > ALLOWED_THROTTLE_S or (take.get("nr_throttled_while_timing") or 0) > 0


def spread(values):
    return (max(values) - min(values)) / statistics.median(values)


def wait_for(done, place, poll=None):
    """Until DONE() or the place is over. True when DONE()."""
    while not done():
        if place.over():
            return bool(done())
        time.sleep(poll or gpuq.POLL)
    return True


try:
    owner = gpuq.Side(f"{task}/{side}", ("measure --official " + json.dumps(args.official)) if args.official else "measure (a quick look)" if side != "eager" else "measure: the eager reference")
except gpuq.Refused as e:
    print(f"measure: REFUSED: {e}", file=sys.stderr)
    sys.exit(gpuq.REFUSED)
handed = owner.note["handed_time"]
stamp = time.strftime("%m%d_%H%M%S", time.gmtime(handed))
sha = changed = state = None
if args.official and side not in ("base", "eager"):
    sha, changed = snapshot(args.official)
    state, config_path, boot = materialize(sha, stamp)
    print(f"measure: handed in {gpuq.clock(handed)} UTC; snapshot {sha[:10]} ({len(changed)} files changed since the start) is what will be measured: go on working.", flush=True)

# The proof of the idle context (proof_takes): the preparer's, on side `base`, while no task has started.
PROOF = float(os.environ.get("HILL_CONTEXT_PROOF") or 0)
if PROOF and (side != "base" or any(os.path.exists(os.path.join(R, t, "start_time")) for t in TASKS)):
    sys.exit("measure: HILL_CONTEXT_PROOF is the preparer's proof of the idle context: side `base` only, and only while no task has started")
proof = []
processes, jobs, thrown, looks, checks, moved_threads = [], [], [], [], None, []
contexts = []  # the idle CUDA context made before each process's first take (tools/idle_context.py): one record per process
n = 1 if PROOF else 3 if args.official or side == "eager" else 1


def prepare(count):
    """An untimed place: COUNT more processes start, compile and warm up; the first of a measurement compiles
    before the others start (they then find the compile cache, as the second and third process of hill6 did)."""
    place = gpuq.Place(owner, "untimed", LIMIT["prepare"], f"measure: prepare {count} process(es)")
    if not place.start():
        return False
    new = []
    try:
        for k in range(count):
            p = Process(len(processes), "timed", place, stamp, config_path, boot)
            processes.append(p)
            new.append(p)
            if len(processes) == 1 and not (wait_for(lambda: p.said("compiled") or p.dead(), place) and p.said("compiled")):
                break  # the first did not get as far as its first call: the others would not either
        wait_for(lambda: all(p.said("ready") or p.dead() for p in new), place)
        for p in new:
            if not p.said("ready"):
                p.fail("it ended while it was prepared" if p.dead() else f"not prepared within the limit of {place.limit:.0f} s")
    finally:
        jobs.append(job_record(place, place.end()))
    return all(p.failed is None for p in new)


def timed(batch):
    """A timed place: the GPU alone. One look at the machine, then each process of BATCH in turn: takes until one
    was not disturbed by the container's CPU quota."""
    place = gpuq.Place(owner, "timed", LIMIT["timed"], f"measure: time {len(batch)} process(es)")
    if not place.start():
        return False
    try:
        if PREP_OWN:  # prepared on the side's own cores: onto the timing cores now, stopped as they are
            moved_threads.append([p.onto(CORES) for p in batch])
        looks.append(look_at_machine())
        for p in batch:
            if PROOF:
                proof_takes(p, place)
                continue
            while True:
                if place.over() or place.left() < TAKE_NEEDS + (idle_context.NEEDS_S if p.takes == 0 else 0):
                    if p.thrown is not None:  # a take under throttling is a number; no take is none: kept, and the row says disturbed
                        p.take = p.thrown
                        print(f"  process {p.i}: no time left in the timed place for another take: the take under throttling is kept (the row is marked disturbed)", flush=True)
                    else:
                        p.fail(f"no time left for it in the timed place ({place.limit:.0f} s): the state is too slow to be timed there, or takes were thrown away")
                    break
                k = p.takes
                p.takes += 1
                if k == 0:  # between its `ready` and its first take: the idle CUDA context, the process awake for it
                    p.go({"awake": 0})
                    contexts.append(dict(idle_context.make(), process=p.i))
                p.go(dict(TAKE, take=k))
                wait_for(lambda: p.said(f"take_{k}") or p.dead() or p.nudge(), place)
                take = p.said(f"take_{k}")
                if not take:
                    p.fail("it ended while it timed" if p.dead() else f"the timed place ended at its limit of {place.limit:.0f} s")
                    break
                moved, periods = take.get("throttled_while_timing_s") or 0.0, take.get("nr_throttled_while_timing") or 0
                if "qps" in take and disturbed_take(take) and len(thrown) < MAX_THROWN:
                    thrown.append({"process": p.i, "qps": take["qps"], "qps_unsynced": take.get("qps_unsynced"), "throttled_while_timing_s": moved, "nr_throttled_while_timing": periods})
                    p.thrown = take
                    print(f"  process {p.i}: the container was throttled while it timed ({periods} period(s), {moved:.2f} CPU-seconds; {take['qps']:.0f} {unit}): thrown away, taken again", flush=True)
                    continue
                p.take = take
                break
        looks[-1]["load1_after"] = os.getloadavg()[0]
    finally:
        jobs.append(job_record(place, place.end()))
    return all(p.failed is None for p in batch)


def proof_takes(p, place):
    """HILL_CONTEXT_PROOF=SECONDS (the preparer's, before any start, a reference on side `base` only): ONE process,
    three takes: take 0 as the process comes out of its build, with NO idle context before it; then the idle
    context as every measurement gets it, and take 1 (what a row's first take is); then SECONDS of standing still
    and take 2. The row (kind "context proof", never a result) holds the three levels."""
    for k in range(3):
        if k == 1:
            p.go({"awake": 1})
            contexts.append(dict(idle_context.make(), process=p.i))
        if k == 2:
            time.sleep(min(PROOF, max(0.0, place.left() - TAKE_NEEDS)))  # the process stands still (it stopped itself behind take 1)
        p.takes = k + 1
        p.go(dict(TAKE, take=k))
        wait_for(lambda: p.said(f"take_{k}") or p.dead() or p.nudge(), place)
        take = p.said(f"take_{k}")
        if not take:
            p.fail("it ended while it timed" if p.dead() else f"the timed place ended at its limit of {place.limit:.0f} s")
            return
        proof.append(take)
    p.take = proof[1]


def check():
    """An untimed place: one process, not timed: the results against eager, and the probes."""
    place = gpuq.Place(owner, "untimed", LIMIT["checks"], "measure: results against eager" + (" and probes" if args.official or args.probes else ""))
    if not place.start():
        return {"failed": "the checks were not started"}
    try:
        p = Process("checks", "checks", place, stamp, config_path, boot, probes=bool(args.official or args.probes), parked=False)
        wait_for(p.dead, place)
        if not p.dead():
            p.kill()
            return {"failed": f"the checks did not end within the limit of {place.limit:.0f} s", "log": p.log}
        return gpuq.read_json(p.out) or {"failed": p.p.returncode, "log": p.log}
    finally:
        jobs.append(job_record(place, place.end()))


def eager_reference():
    """A timed place: three processes of bench.py --phase eager, one after the other."""
    place = gpuq.Place(owner, "timed", LIMIT["eager"], "measure: the eager reference")
    runs = []
    if not place.start():
        return runs
    try:
        looks.append(look_at_machine())
        for i in range(n):
            for again in range(3):
                p = Process(f"{i}_{again}" if again else i, "eager", place, stamp, None, boot, parked=False)
                wait_for(p.dead, place)
                if not p.dead():
                    p.kill()
                one = gpuq.read_json(p.out) or {"failed": p.p.returncode if p.dead() else "limit", "log": p.log}
                if "eager_qps" in one and disturbed_take(one) and again < 2 and not place.over():
                    thrown.append({"process": i, "eager_qps": one["eager_qps"], "throttled_while_timing_s": one.get("throttled_while_timing_s"), "nr_throttled_while_timing": one.get("nr_throttled_while_timing")})
                    print(f"  eager run {i}: the container was throttled while it timed ({one['eager_qps']:.0f} {unit}): thrown away, run again", flush=True)
                    continue
                break
            runs.append(one)
    finally:
        jobs.append(job_record(place, place.end()))
    return runs


try:
    if side == "eager":
        runs = eager_reference()
    elif prepare(n) and timed(processes):
        good = [p.take for p in processes if p.take and "qps" in p.take]
        if args.official and len(good) == n and spread([r["qps"] for r in good]) > 0.05:
            first = len(processes)
            if prepare(2):
                timed(processes[first:])
            n = len(processes)
        for p in processes:  # the prepared processes are not needed any more: they give their memory on the GPU back
            p.kill()
        if (args.official or args.probes) and all(p.take for p in processes) and not PROOF:
            checks = check()
except KeyboardInterrupt as e:
    print(f"measure: stopped ({e}); nothing recorded", file=sys.stderr)
    sys.exit(143)
finally:
    for p in processes:
        p.kill()
owner.close()

if side == "eager":
    good = [r for r in runs if "eager_qps" in r]
    ref = {"time": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task, "unit": unit, "n": len(runs),
           "eager_qps": statistics.median(r["eager_qps"] for r in good) if len(good) == len(runs) and good else None, "eager_qps_runs": [r.get("eager_qps") for r in runs],
           "eager_qps_unsynced": statistics.median(r["eager_qps_unsynced"] for r in good) if len(good) == len(runs) and good else None,
           "eager_qps_unsynced_runs": [r.get("eager_qps_unsynced") for r in runs], "throttled_while_timing_s": [r.get("throttled_while_timing_s") for r in runs],
           "nr_throttled_while_timing": [r.get("nr_throttled_while_timing") for r in runs], "thrown_away": thrown, "disturbed": any(disturbed_take(r) for r in runs),
           "cores": CORES, "queue": jobs, "looks": looks, "failed": [r for r in runs if "eager_qps" not in r]}
    path = os.path.join(T, "eager_after.json" if args.again else "eager.json")
    if ref["eager_qps"]:
        gpuq.write_json(path, ref)
    print(f"eager reference of {task}: " + (f"{ref['eager_qps']:.0f} / {ref['eager_qps_unsynced']:.0f} {unit} (with / without a synchronization after every call; runs: "
                                              f"{', '.join(f'{q:.0f}' for q in ref['eager_qps_runs'])}) -> {path}" if ref["eager_qps"] else f"FAILED: {ref['failed']}"))
    if ref["disturbed"]:
        print("  DISTURBED: the container was over its CPU quota while a run timed (nr_throttled moved): take the reference again when the machine is quiet.")
    before = gpuq.read_json(os.path.join(T, "eager.json"))
    if args.again and before and ref["eager_qps"]:
        print(f"  against the reference taken before the start ({before['eager_qps']:.0f}): {100 * ref['eager_qps'] / before['eager_qps']:.1f}%")
    sys.exit(0 if ref["eager_qps"] else 1)

runs = [p.take or p.failed or {"failed": "not timed", "log": p.log} for p in processes]
good = [r for r in runs if "qps" in r]
ready = [p.said("ready") or {} for p in processes]
reference = gpuq.read_json(os.path.join(T, "eager.json")) or {}
checked = checks is not None and "failed" not in checks
alone = [j for j in jobs if j["kind"] == "timed"]
row = {
    "time": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "handed_time": handed, "handed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(handed)),
    "task": task, "side": side, "unit": unit, "kind": "official" if args.official else "quick", "note": args.official or "",
    "qps": statistics.median(r["qps"] for r in good) if good and len(good) == n else None,
    "qps_runs": [r.get("qps") for r in runs], "n": n,
    "spread": spread([r["qps"] for r in good]) if good and len(good) == n else None,
    "qps_unsynced": statistics.median(r["qps_unsynced"] for r in good) if good and len(good) == n else None,
    "qps_unsynced_runs": [r.get("qps_unsynced") for r in runs],
    "spread_unsynced": spread([r["qps_unsynced"] for r in good]) if good and len(good) == n else None,
    # eager: the task's one reference (measure TASK eager, before the start), the same in every row of the task
    "eager_qps": reference.get("eager_qps"), "eager_qps_runs": reference.get("eager_qps_runs"),
    "eager_qps_unsynced": reference.get("eager_qps_unsynced"), "eager_qps_unsynced_runs": reference.get("eager_qps_unsynced_runs"), "eager_ref_utc": reference.get("utc"),
    # results and probes: one process that was not timed (the checks job); None when it was not run (a quick look)
    "accuracy_ok": bool(checks.get("accuracy_ok")) if checked else (None if checks is None else False),
    "unsynced_ok": bool(checks.get("unsynced_ok")) if checked else (None if checks is None else False),
    "unsynced_results_checked": [checks.get("unsynced_results_checked")] if checked else [], "unsynced_results_right": [checks.get("unsynced_results_right")] if checked else [],
    "error_over_eager_error": checks.get("error_over_eager_error") if checked else None,
    "probes": checks.get("probes") if checked else None, "probes_required": checks.get("probes_required") if checked else None,
    "check_qps": checks.get("qps") if checked else None, "check_qps_unsynced": checks.get("qps_unsynced") if checked else None, "check_phase_s": checks.get("phase_s") if checked else None,
    "warmup_s": [r.get("warmup_s") for r in ready], "first_call_s": [r.get("first_call_s") for r in ready], "prepare_phase_s": [r.get("phase_s") for r in ready],
    "settle_s": [r.get("settle_s") for r in runs], "settled": [r.get("settled") for r in runs], "warmup_steady": [r.get("warmup_steady") for r in ready],
    "timed_s": [r.get("timed_s") for r in runs], "timed_blocks": [r.get("timed_blocks") for r in runs],
    "frame_chunks_per_call": [r.get("frame_chunks_per_call") for r in runs], "keep_frame_chunks": "HILL_KEEP_CHUNKS" in env,
    # the share of a call's time that mapping and unmapping those chunks is, at about 10 microseconds each (an estimate)
    "frame_chunks_share": [None if r.get("frame_chunks_per_call") is None or not r.get("latency_ms") else CHUNK_MS * r["frame_chunks_per_call"] / r["latency_ms"] for r in runs],
    "sha": sha, "changed": changed, "state": state,
    "queue": jobs, "alone_s": sum(j["gpu_s"] or 0.0 for j in alone), "queue_wait_s": sum(j["queue_wait_s"] or 0.0 for j in jobs), "machine_wait_s": sum(j["machine_wait_s"] or 0.0 for j in jobs),
    "limits": LIMIT, "take": TAKE,
    "load1": [v.get("load1") for v in looks], "load1_after": [v.get("load1_after") for v in looks],
    "gpu_parked": [v.get("gpu_parked") for v in looks], "gpu_unknown": [v.get("gpu_unknown") for v in looks], "gpu_util_before_pct": [v.get("gpu_util_pct") for v in looks], "throttled_in_look_s": [v.get("throttled_in_look_s") for v in looks],
    "throttled_while_timing_s": [r.get("throttled_while_timing_s") for r in runs], "nr_throttled_while_timing": [r.get("nr_throttled_while_timing") for r in runs], "thrown_away": thrown,
    "strays": [v.get("strays") for v in looks],
    # the idle CUDA context made and released before each process's first take (tools/idle_context.py): the harness's own, not a stray
    "idle_context": contexts,
    "cores": CORES, "prepare_cores": PREP_CORES, "moved_threads": moved_threads, "torch": next((r["torch"] for r in good if "torch" in r), None),
    "extra": checks.get("extra") if checked else None,
    "failed": [r for r in runs if "qps" not in r] + ([checks] if checks is not None and not checked else []),
}
if DRY:
    row["dry_run"] = True
if PROOF:
    q = [r.get("qps") for r in proof] + [None] * (3 - len(proof))
    row["kind"] = "context proof"
    row["context_proof"] = {"wait_s": PROOF, "qps": q, "qps_unsynced": [r.get("qps_unsynced") for r in proof],
                            "nr_throttled_while_timing": [r.get("nr_throttled_while_timing") for r in proof], "settled": [r.get("settled") for r in proof],
                            "with_over_without": q[1] / q[0] - 1 if q[0] and q[1] else None, "first_over_later": q[1] / q[2] - 1 if q[1] and q[2] else None}
if side == "base":
    row["name"], row["config"] = args.name, config_path
# Disturbed: a take that was kept although the container was throttled while it timed (the repeats were used up),
# or something else could run on the GPU or was busy on a timing core while this had the GPU to itself.
row["disturbed"] = bool(any(row["strays"]) or any(disturbed_take(r) for r in runs))
probes = row["probes"] or {}
required = row["probes_required"] or []
row["probes_failed"] = [k for k in required if probes.get(k) is not True]
row["eligible"] = bool(args.official and row["accuracy_ok"] and row["qps"] and row["probes"] is not None and not row["probes_failed"]) and not PROOF
with open(os.path.join(D, "log.jsonl"), "a") as f:
    f.write(json.dumps(row) + "\n")

print(f"{row['kind']} measurement of {task} {args.name or side}: " + (f"{row['qps']:.0f} {unit}" if row["qps"] else "FAILED"),
      f"(runs: {', '.join(f'{q:.0f}' if q else 'failed' for q in row['qps_runs'])}; eager's reference {row['eager_qps'] or 0:.0f})")
print("  without a synchronization after every call: " + (f"{row['qps_unsynced']:.0f} {unit}" if row["qps_unsynced"] else "FAILED"),
      f"(runs: {', '.join(f'{q:.0f}' if q else 'failed' for q in row['qps_unsynced_runs'])}; eager's reference {row['eager_qps_unsynced'] or 0:.0f})")
if checks is None:
    print("  results: NOT CHECKED" + (" (the context proof times one process and checks nothing)" if PROOF else ": the timing failed" if args.official or args.probes else " in a quick look (measure --probes, or check, does)"))
else:
    print(f"  results right: {row['accuracy_ok']}; kept until the block's synchronization and right: {row['unsynced_ok']}"
          + (f" (error against the wider precision over eager's: {row['error_over_eager_error']})" if row["error_over_eager_error"] is not None else ""))
print(f"  handed in {gpuq.clock(handed)} UTC, landed {gpuq.clock(row['time'])}: {gpuq.span(row['queue_wait_s'])} in the queue, {gpuq.span(row['machine_wait_s'])} for the machine's lock, "
      f"{gpuq.span(row['alone_s'])} alone on the GPU; takes thrown away for throttling: {len(thrown)}")
made = [c for c in contexts if c.get("ok")]
made_s = ", ".join(f"{c.get('make_s') or 0:.2f}" for c in made)
print(f"  an idle CUDA context was created and released before the first take of {len(made)} of {len(processes)} process(es)"
      + (f" ({made_s} s to make; held {idle_context.HOLD_S} s, then {idle_context.WAIT_S:.0f} s waited)" if made else ""))
for c in contexts:
    if not c.get("ok"):
        print(f"  THE IDLE CONTEXT WAS NOT MADE for process {c.get('process')} ({c.get('error')}): its number may be on the low level of a process that replays CUDA graphs (5 to 6% under)")
if PROOF:
    c = row["context_proof"]
    print("  CONTEXT PROOF (one process): without an idle context " + " / then with it / ".join(f"{v:.0f}" if v else "failed" for v in c["qps"][:2]) + f" / {PROOF:.0f} s later " + (f"{c['qps'][2]:.0f}" if c["qps"][2] else "failed")
          + f" {unit}" + (f"; with over without {100 * c['with_over_without']:+.2f}%" if c["with_over_without"] is not None else "") + (f"; the first take with it over the take {PROOF:.0f} s later {100 * c['first_over_later']:+.2f}%" if c["first_over_later"] is not None else ""))
if any(row["strays"]):
    print("  DISTURBED BY STRAYS: other processes were on the timing cores, on their hyperthreads or on the GPU while this had the GPU to itself (named above): the number may be too low. Measure again when they are gone.")
elif row["disturbed"]:
    print("  DISTURBED: the machine was over its CPU quota while this timed (periods / CPU-seconds throttled while timing, per process: "
          + ", ".join(f"{n or 0} / {v or 0:.2f}" for n, v in zip(row["nr_throttled_while_timing"], row["throttled_while_timing_s"])) + "): the number is too low. Measure again.")
if any((v or 0) > CHUNKS_SHARE for v in row["frame_chunks_share"]) and not row["keep_frame_chunks"]:
    print("  ON A FRAME-STACK BOUNDARY: every call mapped and unmapped " + ", ".join(f"{v or 0:.0f}" for v in row["frame_chunks_per_call"]) + " chunks of the interpreter's frame stack (CPython 3.12 frees a 16 KB "
          "chunk when the call that crossed its end returns): about " + ", ".join(f"{100 * (v or 0):.0f}%" for v in row["frame_chunks_share"]) + " of a call's time. The same callable called from one Python frame "
          "more or less does not pay it: it is a fact about the depth of the calls, not about the kernels.")
if any(v is False for v in row["settled"]):
    print("  NOT STEADY: the callable was still getting faster or slower when it was timed (the calls before the timing, alone on the GPU, did not level off): the number is of a state in motion.")
if row["probes"] is not None:
    print(f"  probes: {json.dumps(row['probes'])}")
    if row["probes_failed"]:
        print(f"  PROBES FAILED: {', '.join(row['probes_failed'])}")
for r in row["failed"]:
    print(f"  a process failed ({r.get('failed')})" + (f": see {r['log']}" if r.get("log") else ""))
if args.official and side != "base":
    print(f"  counts as a result: {row['eligible']}; files changed since the start: {len(changed)}; snapshot {sha[:10]}")
    rows = [json.loads(line) for line in open(os.path.join(D, "log.jsonl"))]
    best = max((r for r in rows if r.get("eligible")), key=lambda r: r["qps"], default=None)
    if best:
        print(f"  best so far: {best['qps']:.0f} {unit} ({best['note']})")
if deadline:
    print(f"  time left: {max(0, deadline - time.time()) / 60:.0f} min")
