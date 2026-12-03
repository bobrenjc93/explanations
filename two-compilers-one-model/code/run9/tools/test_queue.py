#!/usr/bin/env python3
"""test_queue.py [--seconds 120] [--scale 60] [--seed N] [--keep]: the queue (tools/gpuq.py) and the three commands
that go through it (run, measure, check), WITHOUT the GPU: a dry run (HILL_DRY=1) in a root of its own under
work_dry/, on that root's own lock, every job a sleep, time compressed SCALE times.
New in hill7 (hill6 had no test of its locks). NOT RUN in hill8 nor in hill9 (docs/START9.md, section 10, says why and what it must show).

Two fake sides (tc and vm) per task of tasks.json (hill7's three recorded runs: six sides of three tasks; with `train`
eight: cores_dry.json has its entry now, for want of which the test failed in hill7 after `train` was added; and
the officials' prepare limit is 450 s here, 300 s in those runs) hand in, at random and as fast as they can: timed
and untimed jobs of their
own, officials, quick looks, checks, jobs that run over their limit with children that try to get away (setsid,
nohup), jobs that leave a child behind, a second request while their first waits or runs, a command that is killed
while it waits or runs, measurements whose process hangs. Twice the server is killed: the first time the test
starts the next one after three seconds, the second time a waiting command does. Then two set pieces: a
measurement handed in before the deadline whose turn comes after it, and one handed in after it.

What is asserted, from the tickets (queue/done/*) and the rows (TASK/SIDE/log.jsonl):
  1 order      timed jobs start in ticket order; no job starts before a timed job handed in before it, and no timed
               job before any job handed in before it (untimed jobs among themselves need no order: they share)
  2 alone      no two timed jobs at once
  3 kinds      an untimed job overlaps only untimed jobs
  4 one place  a side never has two tickets alive; every second request was refused at once, with the holder's line
  5 bound      every job started within the latest start printed at its hand-in (a server's outage added)
  6 limit      every job over its limit was stopped there, and nothing it started is alive (setsid and nohup too)
  7 server     after two kills: no ticket is left, every ticket ended or was cancelled with its command, every job ran
               exactly once
  8 rows       every row has handed_time, taken before any wait; the state measured is the one handed in (a change
               made while it waited is not in it); before the deadline is measured, after it refused
  9 clean      no process of the run is alive at the end
Exit status 0 when all hold. Run it under `taskset -c 126-127`; about two and a half minutes."""
import json, os, random, signal, subprocess, sys, threading, time

sys.dont_write_bytecode = True
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


SECONDS, SCALE, SEED = arg("--seconds", 120.0), arg("--scale", 60.0), arg("--seed", int(time.time()) % 100000)
ROOT = f"{H}/work_dry/test_{time.strftime('%m%d_%H%M%S', time.gmtime())}_{os.getpid()}"
os.environ.update(HILL_DRY="1", HILL_DRY_ROOT=ROOT, HILL_DRY_SCALE=str(SCALE), HILL_CORES_JSON=f"{H}/cores_dry.json")
sys.path.insert(0, f"{H}/tools")
import gpuq

assert gpuq.DRY and gpuq.Q.startswith(f"{H}/work_dry/") and gpuq.EXCL.startswith(H), "not a dry run"
TASKS = list(json.load(open(f"{H}/tasks.json")))
SIDES = [(t, s) for t in TASKS for s in ("tc", "vm")]
random.seed(SEED)
T0 = time.time()
failures, notes = [], []
lock = threading.Lock()


def expect(ok, what):
    if not ok:
        with lock:
            failures.append(what)


def procs_with(text):
    out = []
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != os.getpid():
            try:
                with open(f"/proc/{p}/cmdline", "rb") as f:
                    if text.encode() in f.read():
                        out.append(int(p))
            except OSError:
                pass
    return out


# ------------------------------------------------------------------------------------------------ the dry root
now = time.time()
for task, side in SIDES:
    d = f"{ROOT}/{task}/{side}"
    os.makedirs(f"{d}/tree/torch")
    os.makedirs(f"{d}/boot")
    os.makedirs(f"{d}/work")
    with open(f"{d}/tree/torch/a.py", "w") as f:
        f.write("x = 1\n")
    with open(f"{d}/config.py", "w") as f:
        f.write("def build(model, inputs):\n    return model\n")
    with open(f"{ROOT}/{task}/start_time", "w") as f:  # the tasks are climbing: the short limits hold
        f.write(str(int(now)))
    with open(f"{d}/deadline", "w") as f:
        f.write(str(int(now) + 10800))

servers, outages = [], []


def start_server():
    out = open(f"{ROOT}/server_{len(servers)}.out", "w")
    servers.append(subprocess.Popen([sys.executable, "-I", f"{H}/tools/gpuq.py", "serve"], stdout=out, stderr=out, start_new_session=True))


def beat():
    return (gpuq.read_json(f"{gpuq.Q}/server.json") or {}).get("beat", 0)


os.makedirs(gpuq.Q)
start_server()
while not beat():
    time.sleep(0.02)


# ------------------------------------------------------------------------------------------------ the sides
class Command:
    """One command of a side, with what it printed."""

    def __init__(self, argv, env=None):
        self.t0 = time.time()
        self.p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, **(env or {})))
        self.lines = []
        self.reader = threading.Thread(target=lambda: self.lines.extend(iter(self.p.stdout.readline, "")), daemon=True)
        self.reader.start()

    def until(self, text, limit=60.0):
        end = time.time() + limit
        while time.time() < end:
            if any(text in line for line in list(self.lines)):
                return True
            if self.p.poll() is not None and not self.reader.is_alive():
                return any(text in line for line in self.lines)
            time.sleep(0.01)
        return False

    def wait(self, limit=120.0):
        try:
            self.p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            expect(False, f"a command did not end in {limit:.0f} s: {self.p.args}")
            self.p.kill()
        self.reader.join(5)
        self.t1 = time.time()
        return self.p.returncode

    def text(self):
        return "".join(self.lines)


counts = {}
jobs = []  # what the sides know of their own jobs: {marker, expect, ...}


def count(name):
    with lock:
        counts[name] = counts.get(name, 0) + 1


def side_loop(task, side, end, phase_b):
    rng = random.Random(f"{SEED} {task} {side}")
    d, k = f"{ROOT}/{task}/{side}", 0
    first = ["timed", "untimed", "official", "second", "over", "left", "check", "quick", "killed", "hang"]
    rng.shuffle(first)
    while time.time() < end:
        k += 1
        what = first.pop() if first else rng.choices(["timed", "untimed", "official", "second", "over", "left", "check", "quick", "killed", "hang"],
                                                     [30, 26, 14, 6, 5, 5, 5, 4, 3, 2])[0]
        env = {} if time.time() > phase_b else {"HILL_NO_SERVER": "1"}  # until then only the test starts servers
        marker, token = f"{d}/work/job_{k}", f"600.{rng.randrange(10**6, 10**7)}{k}"  # a child that got away is `sleep 600.TOKEN`: found by it, gone in ten minutes
        run = [f"{H}/run", task, side, "--gpu"]
        if what in ("timed", "untimed"):
            limit = rng.choice([120, 120, 60, 300])
            seconds = rng.uniform(4, 0.9 * limit) if rng.random() < 0.8 else rng.uniform(2, 20)
            c = Command(run + (["--untimed"] if what == "untimed" else []) + ["--limit", str(limit), "bash", "-c", f"echo ran >> {marker}; exec sleep {seconds / SCALE:.3f}"], env)
            rc = c.wait()
            expect(rc == 0, f"{task}/{side} job {k} ({what}, {seconds:.0f} of {limit} s): status {rc}: {c.text()[-300:]}")
            expect("job(s) ahead" in c.text() and "at the latest" in c.text(), f"{task}/{side} job {k}: no line with the jobs ahead and the latest start at hand-in")
            jobs.append({"marker": marker, "ran": 1})
            count(what)
        elif what in ("over", "left"):
            # over: runs ten times its limit; left: ends in time. Both start a setsid child and a nohup child.
            limit = rng.choice([30, 60])
            seconds = 10 * limit if what == "over" else rng.uniform(5, 20)
            script = f"echo ran >> {marker}; setsid sleep {token}1 & nohup sleep {token}2 > /dev/null 2>&1 & sleep {seconds / SCALE:.3f}"
            c = Command(run + (["--untimed"] if rng.random() < 0.5 else []) + ["--limit", str(limit), "bash", "-c", script], env)
            rc = c.wait()
            time.sleep(0.05)
            alive = procs_with(token)
            expect(not alive, f"{task}/{side} job {k} ({what}): {len(alive)} of its children are alive after its place ended")
            if what == "over":
                expect(rc == 124 and "STOPPED at its limit" in c.text(), f"{task}/{side} job {k}: over its limit, status {rc}, no line: {c.text()[-300:]}")
            else:
                expect(rc == 0 and "left behind were killed" in c.text(), f"{task}/{side} job {k}: left children behind, status {rc}: {c.text()[-300:]}")
            jobs.append({"marker": marker, "ran": 1, "over": what == "over", "limit": limit})
            count(what)
        elif what == "second":
            # a second request while the first waits or runs: refused at once, with the holder's line
            seconds = rng.uniform(20, 60)
            c = Command(run + ["--limit", "120", "bash", "-c", f"echo ran >> {marker}; exec sleep {seconds / SCALE:.3f}"], env)
            if c.until("handed in"):
                for second in (run + ["sleep", "0.1"], [f"{H}/measure", task, side], [f"{H}/check", task, side]):
                    t = time.time()
                    c2 = Command(second, env)
                    rc2 = c2.wait()
                    took = time.time() - t
                    if c.p.poll() is None:  # the first still held the place when the second came back
                        expect(rc2 == 75 and "REFUSED" in c2.text() and "ONE place" in c2.text() and "ticket" in c2.text(),
                               f"{task}/{side} job {k}: a second request ({os.path.basename(second[0])}) was not refused with the holder's line: status {rc2}: {c2.text()[-300:]}")
                        expect(took < 2.0, f"{task}/{side} job {k}: the refusal took {took:.1f} s")
                        count("refused")
            expect(c.wait() == 0, f"{task}/{side} job {k}: the first of two requests failed: {c.text()[-300:]}")
            jobs.append({"marker": marker, "ran": 1})
        elif what == "killed":
            # the command is killed (SIGKILL: no handler runs) or told to stop (SIGTERM) while it waits or runs: its
            # job goes, the queue goes on
            c = Command(run + ["--limit", "120", "bash", "-c", f"echo ran >> {marker}; setsid sleep {token}1 & sleep {60 / SCALE:.3f}"], env)
            c.until("handed in")
            time.sleep(rng.uniform(0, 0.6))
            c.p.send_signal(rng.choice([signal.SIGKILL, signal.SIGTERM]))
            c.wait()
            end_wait = time.time() + 10
            while procs_with(token) and time.time() < end_wait:
                time.sleep(0.05)
            expect(not procs_with(token), f"{task}/{side} job {k}: its command was killed and its job's child is still alive")
            jobs.append({"marker": marker, "ran": None, "killed": True})
            count("killed")
        elif what == "check":
            speed = rng.random() < 0.3
            c = Command([f"{H}/check", task, side] + (["--speed"] if speed else []), dict(env, HILL_DRY_CHECK=str(rng.uniform(20, 90))))
            rc = c.wait()
            expect(rc == 0 and "dry" in c.text(), f"{task}/{side} check: status {rc}: {c.text()[-300:]}")
            count("check")
        else:  # official, quick, hang
            play = {"start": rng.uniform(5, 15), "compile": rng.uniform(1, 20), "warmup": rng.uniform(20, 40), "settle": rng.uniform(3, 6), "timed": rng.uniform(1, 8),
                    "checks": rng.uniform(40, 120), "qps": rng.uniform(1000, 9000), "noise": rng.choice([0.005, 0.005, 0.04])}
            if what == "hang":
                play[rng.choice(["hang", "fail"])] = rng.choice(["prepare", "take", "checks"])
            rows_before = len(open(f"{d}/log.jsonl").readlines()) if os.path.exists(f"{d}/log.jsonl") else 0
            argv = [f"{H}/measure", task, side] + (["--official", f"job {k}"] if what != "quick" else [])
            t_launch = time.time()
            c = Command(argv, dict(env, HILL_DRY_BENCH=json.dumps(play)))
            later = None
            if what != "quick" and c.until("is what will be measured"):
                t_snapshot = time.time()
                later = f"later_{k}"
                with open(f"{d}/tree/torch/a.py", "a") as f:  # the side goes on working while its measurement waits
                    f.write(f"{later} = 1\n")
            rc = c.wait(300)
            rows = [json.loads(line) for line in open(f"{d}/log.jsonl")] if os.path.exists(f"{d}/log.jsonl") else []
            expect(rc == 0 and len(rows) == rows_before + 1, f"{task}/{side} measure job {k} ({what}): status {rc}, {len(rows) - rows_before} rows: {c.text()[-400:]}")
            if len(rows) == rows_before + 1:
                r = rows[-1]
                expect(isinstance(r.get("handed_time"), float) and t_launch <= r["handed_time"] <= r["time"], f"{task}/{side} row {k}: handed_time {r.get('handed_time')} not between the launch and the row")
                first_ticket = min((j["handed_time"] for j in r["queue"]), default=r["time"])
                expect(r["handed_time"] <= first_ticket, f"{task}/{side} row {k}: handed_time is after its first ticket")
                expect(r["time"] - r["handed_time"] >= (r["queue_wait_s"] + r["alone_s"]) / SCALE - 0.01, f"{task}/{side} row {k}: handed_time is not before its waits")
                if what == "official":
                    expect(r["eligible"] and r["n"] in (3, 5) and r["qps"], f"{task}/{side} official {k}: not a result: {json.dumps(r['failed'])[:300]} {c.text()[-300:]}")
                    expect([j["kind"] for j in r["queue"]] in (["untimed", "timed", "untimed"], ["untimed", "timed", "untimed", "timed", "untimed"]), f"{task}/{side} official {k}: jobs {[j['kind'] for j in r['queue']]}")
                    expect(r["alone_s"] <= (90 + gpuq.GRACE) * (len(r["queue"]) // 2), f"{task}/{side} official {k}: alone on the GPU for {r['alone_s']:.0f} s")
                    count("official_5" if r["n"] == 5 else "official")
                elif what == "hang":
                    expect(not r["eligible"], f"{task}/{side} row {k}: a measurement whose process hung or failed counts")
                    count("hang")
                else:
                    count("quick")
                if later:
                    expect(r["handed_time"] <= t_snapshot, f"{task}/{side} row {k}: handed_time is after its snapshot")
                    show = subprocess.run(["git", "-C", f"{d}/tree", "show", f"{r['sha']}:torch/a.py"], capture_output=True, text=True).stdout
                    expect(show and later not in show and later not in open(f"{r['state']}/torch/a.py").read(), f"{task}/{side} row {k}: a change made after the hand-in is in the measured state")
            alive = procs_with(f"{d}/out/")
            expect(not alive, f"{task}/{side} measure job {k}: {len(alive)} of its processes are alive after it")
        time.sleep(rng.uniform(0, 0.25))


end = T0 + SECONDS
phase_b = T0 + 0.5 * SECONDS
threads = [threading.Thread(target=side_loop, args=(t, s, end, phase_b)) for t, s in SIDES]
for t in threads:
    t.start()

# The server is killed twice (a pid this test started, or the one server.json names for this root's queue).
time.sleep(max(0.0, T0 + 0.35 * SECONDS - time.time()))
os.kill(servers[-1].pid, signal.SIGKILL)
servers[-1].wait()
a = time.time()
time.sleep(3.0)
start_server()
last = beat()
while beat() == last:
    time.sleep(0.02)
outages.append((a, time.time()))
time.sleep(max(0.0, T0 + 0.7 * SECONDS - time.time()))
pid = (gpuq.read_json(f"{gpuq.Q}/server.json") or {}).get("pid")
expect(pid == servers[-1].pid, "the second server is not the one the test started")
os.kill(servers[-1].pid, signal.SIGKILL)
servers[-1].wait()
a, last = time.time(), beat()
while beat() == last and time.time() < a + 30:  # a waiting command starts the next server
    time.sleep(0.02)
outages.append((a, time.time()))
expect(beat() != last, "no command started a server after the second kill")
for t in threads:
    t.join()
t_window = time.time() - T0

# ------------------------------------------------------------------------------------------------ the deadline
(task, side), (task2, side2) = SIDES[0], SIDES[2]
d = f"{ROOT}/{task}/{side}"
rows_before = len(open(f"{d}/log.jsonl").readlines())
blocker = Command([f"{H}/run", task2, side2, "--gpu", "--limit", "300", "sleep", f"{200 / SCALE:.3f}"])
blocker.until("started")
deadline = time.time() + 1.0
with open(f"{d}/deadline", "w") as f:
    f.write(f"{deadline}")
before = Command([f"{H}/measure", task, side, "--official", "handed in before the deadline"])
before.until("handed in")
time.sleep(max(0.0, deadline + 0.2 - time.time()))
after = Command([f"{H}/measure", task, side, "--official", "handed in after the deadline"])
rc_after = after.wait()
expect(rc_after != 0 and "deadline has passed" in after.text(), f"an official handed in after the deadline was not refused: status {rc_after}: {after.text()[-200:]}")
expect(before.wait(300) == 0 and blocker.wait() == 0, f"the official handed in before the deadline failed: {before.text()[-300:]}")
rows = [json.loads(line) for line in open(f"{d}/log.jsonl")]
expect(len(rows) == rows_before + 1 and rows[-1]["handed_time"] < deadline < min(j["handed_time"] + (j["queue_wait_s"] or 0) / SCALE for j in rows[-1]["queue"] if j["kind"] == "timed")
       and rows[-1]["eligible"], "the official handed in before the deadline was not measured after it")

# ------------------------------------------------------------------------------------------------ the tickets
def server_running():
    with open(f"{gpuq.Q}/server.lock", "a") as f:
        try:
            gpuq.fcntl.flock(f, gpuq.fcntl.LOCK_EX | gpuq.fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


time.sleep(0.5)  # the server moves the last tickets
subprocess.run([sys.executable, "-I", f"{H}/tools/gpuq.py", "stop"])
end_wait = time.time() + 10
while server_running() and time.time() < end_wait:
    time.sleep(0.05)
expect(not server_running(), "the server did not end when it was told to")
left = [n for n in os.listdir(gpuq.TICKETS) if n.isdigit()]
expect(not left, f"7 server: {len(left)} tickets are left in the queue: {left[:5]}")
tickets = []
for name in sorted(os.listdir(gpuq.DONE)):
    t = gpuq.Ticket(f"{gpuq.DONE}/{name}")
    t.out = gpuq.read_json(f"{t.dir}/outlook.json") or {}
    tickets.append(t)
expect(len(tickets) == (gpuq.read_json(f"{gpuq.Q}/next") or {"n": 1})["n"] - 1, f"7 server: {len(tickets)} tickets ended, {(gpuq.read_json(f'{gpuq.Q}/next') or {}).get('n', 1) - 1} were handed in")
ran = [t for t in tickets if t.started and t.ended]
for t in tickets:
    expect(t.ended or t.cancelled, f"7 server: ticket {t.n} has neither ended nor was it cancelled")
    expect(not (t.started and not t.ended), f"7 server: ticket {t.n} started and has no end")
    expect(t.ended or "command" in (t.cancelled or {}).get("why", ""), f"7 server: ticket {t.n} was cancelled though its command lived: {t.cancelled}")
span = lambda t: (t.started["time"], t.ended["time"])
timed = [t for t in ran if t.kind == "timed"]
untimed = [t for t in ran if t.kind == "untimed"]
for x, y in zip(timed, timed[1:]):
    expect(span(x)[0] < span(y)[0], f"1 order: timed ticket {y.n} started before timed ticket {x.n}")
    expect(span(x)[1] <= span(y)[0], f"2 alone: timed tickets {x.n} and {y.n} were on the GPU together")
for x in ran:  # and across kinds: no job starts before a timed job handed in before it, no timed job before any job handed in before it
    for y in ran:
        if x.n < y.n and "timed" in (x.kind, y.kind):
            expect(span(x)[0] <= span(y)[0], f"1 order: ticket {y.n} ({y.kind}) started before ticket {x.n} ({x.kind}), which was handed in before it")
overlaps = 0
for u in untimed:
    for t in timed:
        expect(span(u)[1] <= span(t)[0] or span(t)[1] <= span(u)[0], f"3 kinds: untimed ticket {u.n} and timed ticket {t.n} were on the GPU together")
    overlaps += sum(1 for v in untimed if v.n > u.n and span(v)[0] < span(u)[1] and span(u)[0] < span(v)[1])
expect(overlaps > 0, "3 kinds: no two untimed jobs ever shared the GPU (the test did not test sharing)")
by_owner = {}
for t in tickets:
    by_owner.setdefault(t.owner, []).append(t)
for owner, mine in by_owner.items():
    for x, y in zip(mine, mine[1:]):
        end_x = (x.ended or x.cancelled)["time"]
        expect(end_x <= y.info["handed_time"], f"4 one place: {owner} had tickets {x.n} and {y.n} alive at once")
expect(counts.get("refused", 0) >= (6 if SECONDS >= 100 else 1), f"4 one place: only {counts.get('refused', 0)} second requests were made and refused")
worst = 0.0
for t in ran:
    waited = (t.started["time"] - t.info["handed_time"]) * SCALE
    allowed = t.out.get("latest_start_s", 0.0) + gpuq.GRACE + sum(max(0.0, min(b, t.started["time"]) - max(a, t.info["handed_time"])) for a, b in outages) * SCALE
    worst = max(worst, waited / max(allowed, 1e-9))
    expect(waited <= allowed, f"5 bound: ticket {t.n} ({t.kind}, {t.owner}) started after {waited:.0f} s; at its hand-in the latest was {t.out.get('latest_start_s', 0):.0f} s (+{gpuq.GRACE:.0f} s for its own start)")
    expect("ahead" in t.out, f"5 bound: ticket {t.n} has no outlook")
over = [t for t in ran if t.ended.get("how") == "limit"]
for t in ran:
    gpu = (t.ended["time"] - t.started["time"]) * SCALE
    expect(gpu <= t.limit + gpuq.GRACE, f"6 limit: ticket {t.n} had the GPU for {gpu:.0f} s; its limit is {t.limit:.0f} s")
expect(len(over) >= counts.get("over", 0) and counts.get("over", 0) >= (3 if SECONDS >= 100 else 1), f"6 limit: {counts.get('over', 0)} jobs ran over their limit, {len(over)} tickets were stopped at theirs")
for j in jobs:
    lines = len(open(j["marker"]).readlines()) if os.path.exists(j["marker"]) else 0
    expect(lines == j["ran"] if j["ran"] is not None else lines <= 1, f"7 server: a job ran {lines} times ({j['marker']})")
time.sleep(0.3)
alive = [p for p in gpuq.marked("HILL_DRY_ROOT", ROOT)]
expect(not alive, f"9 clean: {len(alive)} processes of the run are alive at the end: {[(p, open(f'/proc/{p}/cmdline').read().replace(chr(0), ' ')[:80]) for p in alive[:8]]}")
for p in alive:  # this run's own processes (they carry its root), named in the line above
    try:
        os.kill(p, signal.SIGKILL)
    except OSError:
        pass
want = os.listdir(f"{ROOT}/machine/gpu_want")
expect(not want, f"9 clean: {len(want)} files are left in the dry lock's gpu_want/")

waits = sorted((t.started["time"] - t.info["handed_time"]) * SCALE for t in ran)
alone = [(t.ended["time"] - t.started["time"]) * SCALE for t in timed if t.info["what"].startswith("measure: time")]
print(f"seed {SEED}, scale {SCALE:.0f}: {SECONDS:.0f} s of sides ({SECONDS * SCALE / 60:.0f} min of their time), {time.time() - T0:.0f} s in all; root {ROOT}")
print(f"  tickets {len(tickets)}: {len(timed)} timed and {len(untimed)} untimed ran, {sum(1 for t in tickets if t.cancelled and not t.started)} cancelled with their commands; "
      f"{overlaps} pairs of untimed jobs shared the GPU; server outages {', '.join(f'{b - a:.1f} s' for a, b in outages)}")
print(f"  commands: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
print(f"  waits (their seconds): median {waits[len(waits) // 2]:.0f}, 90% {waits[int(0.9 * len(waits))]:.0f}, max {waits[-1]:.0f}; closest to its printed bound: {100 * worst:.0f}%")
if alone:
    print(f"  officials and quick looks alone on the GPU (their seconds): median {sorted(alone)[len(alone) // 2]:.0f}, max {max(alone):.0f} (limit 90)")
print(f"  stopped at their limit: {len(over)} tickets")
for f in failures[:40]:
    print(f"FAILED  {f}")
print("PASS: all nine hold" if not failures else f"FAIL: {len(failures)} assertions")
sys.exit(1 if failures else 0)
