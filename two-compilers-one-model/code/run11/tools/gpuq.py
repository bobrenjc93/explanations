#!/usr/bin/env python3
"""gpuq.py: the experiment's ONE queue for the GPU. Everything of the experiment that touches the GPU (official
measurements, quick looks, `check`, the sides' own `run --gpu` jobs, the checks after the deadline, probes/run.sh)
is a ticket here; first come first served by ticket number.
New in hill7. hill6 had two flocks (gpu.lock per experiment, TASK/gpu.lock for `check`) and no order: see
docs/climb6_gpu_account.md for what that cost.

    gpuq.py serve                       the server (one per queue: start.sh starts it; a client that finds none starts it)
    gpuq.py status                      who is in the queue (owner, kind, state, limit; never a command line)
    gpuq.py run --owner O --kind timed|untimed --limit S [--what TEXT] [--log FILE] [--own-lock] -- COMMAND...
                                        hand COMMAND in as one job, wait for its turn, run it, exit with its status
                                        (--own-lock, untimed only: COMMAND takes the machine's lock itself, shared,
                                        through gpu_shared.sh: tools/outside.sh)
    gpuq.py hold TICKETDIR [-- COMMAND...]   (internal: what runs under the machine's lock)
    gpuq.py stop                        ends the server (tickets stay; the next server serves them)

The rules the server keeps (the bounds are in docs/HANDOVER.md):
  kinds     TIMED: alone on the GPU. UNTIMED: together with other untimed jobs, never with a timed one.
  order     tickets are admitted in number order and never overtaken: the lowest waiting ticket is admitted when no
            timed ticket is admitted and unfinished (an untimed one at once then; a timed one when every admitted
            untimed job has the machine's lock, which it then waits for them to give back). So a waiting timed job
            is served before every untimed job handed in after it, and an untimed job before every timed job handed
            in after it: neither starves.
  one place an owner (TASK/SIDE) has at most one job waiting or running: a flock on queue/sides/OWNER.lock held by
            the command from hand-in to its end; a second request is refused at once (exit 75) with the holder's line.
  limits    every job names its GPU seconds when it is handed in; at the limit everything of it is killed, with a line.
  locks     no lock is held while another is waited for: the side's lock is only tried, never waited for; a ticket is
            a directory, not a lock; the machine's lock is taken last, by the admitted job itself, and ONLY through
            /home/dev/local/hill11/machine/gpu_excl.sh (timed) and gpu_shared.sh (untimed).
  end       when a place ends, what its job left behind is killed: its session, then every process that carries the
            ticket in its environment (HILL_TICKET; nohup and setsid do not escape that). Processes a measurement
            parks between its places (HILL_PARK) are stopped (SIGSTOP), not killed: they cannot compute outside a place.

A ticket is a directory queue/tickets/NNNNNN/: ticket.json (owner, kind, limit_s, handed_time, what, the client's
pid), outlook.json (jobs ahead and the latest start, as printed at hand-in), granted (the server), started (the
job, when it has the machine's lock), release (a staged job's client: done), ended (rc, how, GPU seconds) or
cancelled. The server moves an ended ticket to queue/done/ and writes one line to queue/log.jsonl. All of the
server's state is these files: a server that is killed loses nothing, and the next one goes on from them.

HILL_DRY=1: a dry run. The queue lives under HILL_DRY_ROOT (a directory under work_dry/), the lock is a file of
that directory (tools/dry_excl.sh, dry_shared.sh: the machine's two scripts with another path), never the machine's;
HILL_DRY_SCALE=N compresses time (every limit, grace and poll is divided by N; printed seconds stay the job's own)."""
import ctypes, fcntl, json, os, signal, subprocess, sys, time

HILL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUQ = os.path.abspath(__file__)
DRY = bool(os.environ.get("HILL_DRY"))
if DRY:
    ROOT = os.path.abspath(os.environ.get("HILL_DRY_ROOT") or f"{HILL}/work_dry/default")
    if not ROOT.startswith(f"{HILL}/work_dry/"):
        sys.exit("gpuq: a dry root is a directory under work_dry/")
    SCALE = float(os.environ.get("HILL_DRY_SCALE") or 1.0)
    EXCL, SHARED = f"{HILL}/tools/dry_excl.sh", f"{HILL}/tools/dry_shared.sh"
    GRACE = float(os.environ.get("HILL_DRY_GRACE") or 15.0 + 0.6 * SCALE)  # a process start does not compress
    POLL = 0.02
else:
    ROOT, SCALE = HILL, 1.0
    EXCL, SHARED = "/home/dev/local/hill11/machine/gpu_excl.sh", "/home/dev/local/hill11/machine/gpu_shared.sh"
    GRACE = 15.0  # per job, on top of its limit: ask (5 s), kill (5 s), the looks of the server and the next client
    POLL = 0.2
Q = f"{ROOT}/queue"
TICKETS, DONE, SIDES, SCRIPTS = f"{Q}/tickets", f"{Q}/done", f"{Q}/sides", f"{Q}/scripts"
WANT = f"{ROOT}/machine/gpu_want" if DRY else "/home/dev/local/hill10/machine/gpu_want"  # where EXCL keeps its file while it waits (THE MACHINE'S: hill11/machine/gpu_excl.sh)
KINDS = ("timed", "untimed")
OWN_DEFAULT, OWN_MAX = 120.0, 300.0  # a side's own job: seconds of GPU time (RULES.md)
REFUSED = 75


def real(seconds):
    return seconds / SCALE


def write_json(path, value):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clock(t):
    return time.strftime("%H:%M:%S", time.gmtime(t))


def span(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds} s" if seconds < 120 else f"{seconds // 60} min {seconds % 60:02d} s"


def say(text):
    print(f"gpuq: {text}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ processes
def start_of(pid):
    """A process's start time in clock ticks (with the pid: a name that is not used again), None when it is gone."""
    try:
        fields = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def alive(who):
    return bool(who) and start_of(who[0]) == who[1]


def me():
    return [os.getpid(), start_of(os.getpid())]


def marked(name, value):
    """The live processes that carry NAME=VALUE in their environment."""
    needle, out = f"{name}={value}".encode(), []
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != os.getpid():
            try:
                with open(f"/proc/{p}/environ", "rb") as f:
                    if needle in f.read().split(b"\0"):
                        out.append(int(p))
            except OSError:
                pass
    return out


def named(text):
    """The live processes whose command line has TEXT (a ticket's directory: its script, flock and holder)."""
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


def clear_wants():
    """A timed job's script (EXCL) keeps a file named by its pid in the machine's gpu_want/ while it waits for the
    lock, and every untimed job on the machine waits while there is one (for up to 30 minutes: the sixth climb lost
    20 behind a file a stopped measurement had left). The script takes its file out when it has the lock or ends,
    but not when it is killed outright, or told to stop between making the file and setting its trap (the dry test
    met that 0.35 s after an admission). So: the file of a script THIS queue started (queue/scripts/PID, written
    when the script is started) whose process is gone is removed, if it is no younger than that script. Nothing
    else in that directory is touched. Called by the server at every look and by a command that gives a place up."""
    removed = []
    try:
        names = os.listdir(SCRIPTS)
    except OSError:
        return removed
    for name in names:
        record = read_json(f"{SCRIPTS}/{name}")
        if record is None or alive(record.get("who")):
            continue
        want = f"{WANT}/{name}"
        try:
            if os.path.getmtime(want) <= record.get("time", 0) + 10:  # made by that script, not by a later process of the same pid
                os.remove(want)
                removed.append(record.get("ticket"))
        except OSError:
            pass  # the script took it out itself
        try:
            os.remove(f"{SCRIPTS}/{name}")
        except OSError:
            pass
    return removed


def park_mark(owner):
    return f"{Q}|{owner}"


def kill_left(ticket_dir, owner, park=True):
    """The end of a place: what carries the ticket is killed, what the owner parked is stopped (PARK: by the holder,
    at the place's end; the server does it only for an owner that has no other ticket, so that it never stops the
    processes of the owner's next place)."""
    killed = 0
    for _ in range(5):
        pids = marked("HILL_TICKET", ticket_dir)
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except OSError:
                pass
        time.sleep(0.05)
    for pid in marked("HILL_PARK", park_mark(owner)) if park else ():
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            pass
    return killed


# ------------------------------------------------------------------------------------------------ tickets
class Ticket:
    def __init__(self, d):
        self.dir, self.n = d, int(os.path.basename(d))
        self.info = read_json(f"{d}/ticket.json") or {}
        self.kind, self.limit, self.owner = self.info.get("kind"), float(self.info.get("limit_s") or 0), self.info.get("owner")
        self.granted, self.started = read_json(f"{d}/granted"), read_json(f"{d}/started")
        self.ended, self.cancelled = read_json(f"{d}/ended"), read_json(f"{d}/cancelled")

    @property
    def finished(self):
        return bool(self.ended or self.cancelled)

    def left(self, now):
        """Seconds until its place has ended, at the latest."""
        if not self.started:
            return self.limit + GRACE
        return max(0.0, self.limit + GRACE - (now - self.started["time"]) * SCALE)


def live():
    """The tickets in the queue's directory, in order (a finished one is there until the server has moved it)."""
    out = []
    try:
        names = sorted(n for n in os.listdir(TICKETS) if n.isdigit())
    except OSError:
        return out
    for n in names:
        t = Ticket(f"{TICKETS}/{n}")
        if t.info:
            out.append(t)
    return out


def outlook(n, kind, tickets=None, now=None):
    """(jobs ahead of ticket N, seconds until it starts at the latest): every job ahead runs to its limit and its
    grace; untimed jobs that follow each other run together; the machine's other work is not in it."""
    now = now or time.time()
    ahead = [t for t in (tickets if tickets is not None else live()) if t.n < n and not t.finished]
    timed_end = untimed_end = 0.0  # when the last timed job ahead has ended; when the untimed jobs since then have
    for t in ahead:
        if t.kind == "timed":
            start = 0.0 if t.started else max(timed_end, untimed_end)
            timed_end = untimed_end = start + t.left(now)
        else:
            start = 0.0 if t.started else timed_end
            untimed_end = max(untimed_end, start + t.left(now))
    return len(ahead), (max(timed_end, untimed_end) if kind == "timed" else timed_end)


def hand_in(owner, kind, limit, what, client=None):
    """A new ticket: its number is taken and its directory appears under one short lock, so numbers are hand-in order."""
    os.makedirs(TICKETS, exist_ok=True)
    os.makedirs(DONE, exist_ok=True)
    with open(f"{Q}/counter.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        n = int((read_json(f"{Q}/next") or {"n": 1})["n"])
        write_json(f"{Q}/next", {"n": n + 1})
        d = f"{TICKETS}/{n:06d}"
        os.mkdir(d + ".new")
        handed = time.time()
        write_json(f"{d}.new/ticket.json", {"n": n, "owner": owner, "kind": kind, "limit_s": limit, "handed_time": handed, "what": what[:300], "client": client or me()})
        os.rename(d + ".new", d)
    ahead, latest = outlook(n, kind)
    write_json(f"{d}/outlook.json", {"ahead": ahead, "latest_start_s": latest, "time": time.time()})
    return Ticket(d), ahead, latest


# ------------------------------------------------------------------------------------------------ the server
def log_done(d):
    t = Ticket(d)
    info, out = t.info, read_json(f"{d}/outlook.json") or {}
    row = {"n": t.n, "owner": t.owner, "kind": t.kind, "limit_s": t.limit, "what": info.get("what"), "handed_time": info.get("handed_time"),
           "ahead": out.get("ahead"), "latest_start_s": out.get("latest_start_s"),
           "granted_time": (t.granted or {}).get("time"), "started_time": (t.started or {}).get("time"),
           "ended_time": (t.ended or t.cancelled or {}).get("time"), "rc": (t.ended or {}).get("rc"),
           "how": (t.ended or {}).get("how") or ("cancelled: " + str((t.cancelled or {}).get("why"))), "killed_left": (t.ended or {}).get("killed_left")}
    if row["started_time"] and row["handed_time"]:
        row["wait_s"] = (row["started_time"] - row["handed_time"]) * SCALE
        row["machine_wait_s"] = (row["started_time"] - row["granted_time"]) * SCALE if row["granted_time"] else None
        row["gpu_s"] = (row["ended_time"] - row["started_time"]) * SCALE if row["ended_time"] else None
    with open(f"{Q}/log.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    open(f"{d}/logged", "w").close()


def off_timing_cores():
    """The server looks at its files five times a second: not on a timing core, and nowhere outside the
    experiment's cores (the machine's other work has the rest): on the sides' own cores of cores.json, all of them,
    so that it is never one side's burden. (Before the first GPU run it took every core of the machine but the
    timing cores.)"""
    def cores(spec):
        out = set()
        for part in spec.split(","):
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
        return out

    try:
        table = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{HILL}/cores.json"))
        own = set().union(*(cores(spec) for sides in table.values() if isinstance(sides, dict) for spec in sides.values()))
        os.sched_setaffinity(0, (own - cores(table["timed"])) or own)
    except (OSError, ValueError, KeyError, TypeError):
        pass


def serve():
    os.makedirs(TICKETS, exist_ok=True)
    os.makedirs(DONE, exist_ok=True)
    if not DRY:
        off_timing_cores()
    lock = open(f"{Q}/server.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("gpuq: a server is already running for this queue")
    write_json(f"{Q}/server.json", {"pid": os.getpid(), "started": time.time(), "dry": DRY, "scale": SCALE})
    if os.path.exists(f"{Q}/stop"):
        os.remove(f"{Q}/stop")
    for name in sorted(os.listdir(DONE)):  # a server that was killed between moving a ticket and logging it
        if name.isdigit() and not os.path.exists(f"{DONE}/{name}/logged"):
            log_done(f"{DONE}/{name}")
    suspects = {}

    def alone(t):
        return not any(x.owner == t.owner and x.n != t.n and not x.finished for x in tickets)

    while not os.path.exists(f"{Q}/stop"):
        now, tickets = time.time(), live()
        for t in tickets:
            if not t.finished and t.started and not alive(t.started.get("holder")):
                left = kill_left(t.dir, t.owner, alone(t))  # its holder died: the machine's lock is free again, so nothing of it may go on
                write_json(f"{t.dir}/ended", {"time": time.time(), "rc": None, "how": "lost: its holder died", "killed_left": left})
            elif not t.finished and t.started and (now - t.started["time"]) * SCALE > t.limit + GRACE:
                left = kill_left(t.dir, t.owner, alone(t))  # the backstop: the holder stops its job at the limit itself
                for pid in named(t.dir):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                write_json(f"{t.dir}/ended", {"time": time.time(), "rc": None, "how": "killed by the server: over its limit and its grace", "killed_left": left})
            elif not t.finished and not t.started and not alive(t.info.get("client")):
                # Its command is gone. Not admitted: the place is given up. Admitted: its script may still be waiting
                # for the machine's lock (it ends by itself then); gone too in two looks: given up.
                if t.granted and named(t.dir):
                    suspects.pop(t.n, None)
                elif t.granted and suspects.setdefault(t.n, now) > now - real(2.0):
                    pass
                else:
                    write_json(f"{t.dir}/cancelled", {"time": time.time(), "why": "its command is gone"})
        tickets = live()
        for t in tickets:
            if t.finished:
                kill_left(t.dir, t.owner, park=False)
                os.rename(t.dir, f"{DONE}/{t.n:06d}")
                log_done(f"{DONE}/{t.n:06d}")
        tickets = [t for t in tickets if not t.finished]
        for t in tickets:
            if t.granted:
                continue
            if any(x.granted and x.kind == "timed" for x in tickets):
                break
            if t.kind == "timed" and not all(x.started for x in tickets if x.granted):
                break
            write_json(f"{t.dir}/granted", {"time": time.time()})
            t.granted = True
            if t.kind == "timed":
                break
        for n in clear_wants():
            say(f"server: took out the file that the script of ticket {n} had left in {WANT} (the script is gone)")
        write_json(f"{Q}/server.json", {"pid": os.getpid(), "beat": time.time(), "dry": DRY, "scale": SCALE})
        time.sleep(POLL)
    os.remove(f"{Q}/stop")


def ensure_server():
    """Starts a server when none holds the server's lock (the lock decides: of two that start, one stays)."""
    os.makedirs(Q, exist_ok=True)
    with open(f"{Q}/server.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(lock, fcntl.LOCK_UN)
    if os.environ.get("HILL_NO_SERVER"):  # a test that kills the server and starts the next one itself
        return False
    with open(f"{Q}/server.out", "a") as out:
        subprocess.Popen([sys.executable, "-I", GPUQ, "serve"], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True, cwd=Q)
    return True


def script_env(env=None):
    """The environment of a job: in a dry run the lock's directory, and no GPU for anything it starts."""
    env = dict(os.environ if env is None else env)
    if DRY:
        env.update(HILL_DRY_LOCKDIR=f"{ROOT}/machine", HILL_DRY_SHARED_POLL=f"{real(5.0):.3f}", CUDA_VISIBLE_DEVICES="")
    return env


# ------------------------------------------------------------------------------------------------ a side's place
class Refused(Exception):
    pass


class Side:
    """An owner's one place: a lock that is tried, never waited for, held by the command until it ends."""

    def __init__(self, owner, what):
        os.makedirs(SIDES, exist_ok=True)
        self.owner, self.name = owner, owner.replace("/", "_")
        self.fd = os.open(f"{SIDES}/{self.name}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self.fd)
            holder = read_json(f"{SIDES}/{self.name}.json") or {}
            with open(f"{Q}/refused.jsonl", "a") as f:  # for tools/audit.py: how often a side asked for a second place
                f.write(json.dumps({"time": time.time(), "owner": owner, "what": what[:300], "holder": holder.get("what"), "holder_ticket": holder.get("ticket")}) + "\n")
            raise Refused(self.holder()) from None
        self.note = {"owner": owner, "what": what[:300], "handed_time": time.time(), "client": me(), "ticket": None}
        write_json(f"{SIDES}/{self.name}.json", self.note)

    def holder(self):
        h = read_json(f"{SIDES}/{self.name}.json") or {}
        line = f"{self.owner} has ONE place in the GPU queue and it is taken by: {h.get('what', '(not known)')} (handed in {clock(h.get('handed_time', 0))} UTC"
        t = Ticket(f"{TICKETS}/{h['ticket']:06d}") if h.get("ticket") else None
        if t and t.info and not t.finished:
            if t.started:
                line += f"; ticket {t.n}, {t.kind}, running, at most {span(t.left(time.time()))} more"
            else:
                ahead, latest = outlook(t.n, t.kind)
                line += f"; ticket {t.n}, {t.kind}, waiting, {ahead} ahead, starts within {span(latest)}"
        elif h.get("stage"):
            line += f"; {h['stage']}"
        return line + "). Wait for it or stop it; meanwhile work on the CPU."

    def ticket(self, n, stage=None):
        self.note.update(ticket=n, stage=stage)
        write_json(f"{SIDES}/{self.name}.json", self.note)

    def close(self):
        os.close(self.fd)


class Place:
    """One job of a side: handed in, admitted, under the machine's lock, ended. With ARGV the job is that command
    (run() returns its status). Without, it is staged: start() returns when the lock is held, the client does the
    work itself and calls end(); its processes carry HILL_PARK (mark_parked) or HILL_TICKET (mark_job)."""

    def __init__(self, side, kind, limit, what, quiet=False, own_lock=False):
        self.side, self.kind, self.limit, self.what, self.quiet = side, kind, float(limit), what, quiet
        # OWN_LOCK (untimed only; tools/outside.sh): the job takes the machine's lock ITSELF, shared, through
        # gpu_shared.sh (a script of the machine's other work that does so). Under a hold of the queue's own that
        # can stall both: gpu_shared.sh first waits while a timed job has a file in gpu_want/, and a timed job the
        # queue admits meanwhile waits for the outer shared lock. So such a job runs under the queue's holder
        # WITHOUT the queue's lock script: it has its place and its limit, and the machine's lock is its own.
        self.own_lock = bool(own_lock and kind == "untimed")
        self.t, self.ahead, self.latest = hand_in(side.owner, kind, self.limit, what)
        self.d, self.n, self.handed = self.t.dir, self.t.n, self.t.info["handed_time"]
        side.ticket(self.n, what)
        self.script = None
        say(f"ticket {self.n} ({kind}, limit {span(self.limit)}) handed in {clock(self.handed)} UTC; {self.ahead} job(s) ahead; "
            f"it starts within {span(self.latest)} at the latest (the limits of the jobs ahead; the machine's other work aside)")

    def mark_job(self, env):
        return dict(env, HILL_TICKET=self.d)

    def mark_parked(self, env):
        return dict(env, HILL_PARK=park_mark(self.side.owner))

    def _stopped(self, signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    def _wait(self, name, also=None):
        """Until file NAME of the ticket is there (True) or the ticket is cancelled or ended or ALSO() says stop (False)."""
        looked = 0.0
        while True:
            if os.path.exists(f"{self.d}/{name}") or os.path.exists(f"{DONE}/{self.n:06d}/{name}"):
                return True
            if not os.path.isdir(self.d) or os.path.exists(f"{self.d}/cancelled") or os.path.exists(f"{self.d}/ended") or (also and also()):
                return os.path.exists(f"{self.d}/{name}") or os.path.exists(f"{DONE}/{self.n:06d}/{name}")
            if time.time() - looked > real(3.0):
                looked = time.time()
                if ensure_server():
                    say("no server was running for the queue: started one")
            time.sleep(POLL)

    def start(self, argv=None, env=None, cwd=None, stdout=None):
        old = {s: signal.signal(s, self._stopped) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            if not self._wait("granted"):
                return False
            self.granted = time.time()
            tail = ["--", *argv] if argv else []
            lock = [] if self.own_lock else ["bash", EXCL if self.kind == "timed" else SHARED]
            self.script = subprocess.Popen([*lock, sys.executable, "-I", GPUQ, "hold", self.d, *tail],
                                           env=script_env(env), cwd=cwd, stdout=stdout, stderr=subprocess.STDOUT if stdout else None, start_new_session=True)
            if self.kind == "timed":  # its file in gpu_want/ is named by this pid: clear_wants() takes it out if the script dies with it there
                os.makedirs(SCRIPTS, exist_ok=True)
                write_json(f"{SCRIPTS}/{self.script.pid}", {"ticket": self.n, "who": [self.script.pid, start_of(self.script.pid)], "time": time.time()})
            if not self._wait("started", also=lambda: self.script.poll() is not None):
                if self.script.poll() is not None:
                    say(f"ticket {self.n}: the lock's script ({EXCL if self.kind == 'timed' else SHARED}) ended with status {self.script.returncode} before the job had the lock: the job did not run")
                self.give_up("its script ended before it had the machine's lock")
                return False
            self.started = (read_json(f"{self.d}/started") or read_json(f"{DONE}/{self.n:06d}/started") or {}).get("time", time.time())
            if not self.quiet:
                say(f"ticket {self.n} started {clock(self.started)} UTC: {span((self.granted - self.handed) * SCALE)} in the queue, {span((self.started - self.granted) * SCALE)} for the machine's lock")
            return True
        except KeyboardInterrupt:
            self.give_up("its command was stopped")
            raise
        finally:
            for s, h in old.items():
                signal.signal(s, h)

    def give_up(self, why):
        if not os.path.exists(f"{self.d}/started") and os.path.isdir(self.d):
            write_json(f"{self.d}/cancelled", {"time": time.time(), "why": why})
        if self.script and self.script.poll() is None:
            try:
                os.killpg(self.script.pid, signal.SIGTERM)  # the script's trap takes its file out of gpu_want/; the holder ends its job
            except OSError:
                pass
            try:
                self.script.wait(timeout=real(GRACE) + 5)
            except subprocess.TimeoutExpired:
                pass
        clear_wants()

    def left(self):
        return self.limit - (time.time() - self.started) * SCALE

    def over(self):
        return not os.path.isdir(self.d) or os.path.exists(f"{self.d}/ended")

    def end(self):
        """The end of the place: for a staged job its client says so; then the holder's word (the `ended` file)."""
        if self.script is None:
            return {"how": "cancelled"}
        old = {s: signal.signal(s, self._stopped) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            try:
                if os.path.isdir(self.d) and not os.path.exists(f"{self.d}/ended"):
                    write_json(f"{self.d}/release", {"time": time.time()})
            except OSError:
                pass  # ended meanwhile (at its limit): the server has moved the ticket
            self.script.wait()
        except KeyboardInterrupt:
            self.give_up("its command was stopped")
            raise
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        return self.result()

    def result(self):
        ended = read_json(f"{self.d}/ended") or read_json(f"{DONE}/{self.n:06d}/ended") or {"how": "no word of its end", "time": time.time(), "rc": self.script.returncode if self.script else None}
        ended["gpu_s"] = (ended["time"] - self.started) * SCALE if getattr(self, "started", None) else None
        ended["queue_wait_s"] = (getattr(self, "granted", ended["time"]) - self.handed) * SCALE
        ended["machine_wait_s"] = (self.started - self.granted) * SCALE if getattr(self, "started", None) else None
        return ended

    def run(self, argv, env=None, cwd=None):
        """A job that is one command. Returns (status, the holder's word)."""
        if not self.start(argv, env, cwd):
            return REFUSED, {"how": "cancelled before it started"}
        old = {s: signal.signal(s, self._stopped) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            self.script.wait()
        except KeyboardInterrupt:
            self.give_up("its command was stopped")
            raise
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        ended = self.result()
        return (ended["rc"] if ended.get("rc") is not None else 1), ended


# ------------------------------------------------------------------------------------------------ the holder
def hold(d, argv):
    """What runs under the machine's lock (the protocol script has taken it): says `started`, runs the command in a
    session of its own or waits for the client's `release`, stops everything at the limit, says `ended`."""
    t = Ticket(d)
    limit, owner, client = t.limit, t.owner, t.info.get("client")
    write_json(f"{d}/started", {"time": time.time(), "holder": me()})
    began, how, rc, process = time.time(), "ended", 0, None

    def with_parent():
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: gone with the holder

    def stop():
        if process is None or process.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, real(5.0)), (signal.SIGKILL, real(5.0))):
            try:
                os.killpg(process.pid, sig)
                os.kill(process.pid, sig)
            except OSError:
                pass
            end = time.time() + wait
            while time.time() < end and process.poll() is None:
                time.sleep(min(POLL, 0.05))
        process.wait()

    told = []
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda signum, frame: told.append(signum))
    if argv and alive(client):
        # the job carries its ticket (what it leaves behind is found by it) and does not inherit the machine's lock (close_fds)
        process = subprocess.Popen(argv, env=dict(os.environ, HILL_TICKET=d), start_new_session=True, preexec_fn=with_parent, close_fds=True)
    while True:
        if process is not None and process.poll() is not None:
            rc = process.returncode
            break
        if not argv and os.path.exists(f"{d}/release"):
            break
        if (time.time() - began) * SCALE > limit:
            how, rc = "limit", 124
            print(f"gpuq: ticket {t.n} STOPPED at its limit of {span(limit)} of GPU time ({t.kind}): everything of the job is killed. "
                  f"Hand in a shorter job (a side's own job: --limit up to {OWN_MAX:.0f} s), or split it.", file=sys.stderr, flush=True)
            break
        if told:
            how, rc = "told to stop", 143
            break
        if not alive(client):
            how, rc = "its command is gone", 143
            break
        time.sleep(min(POLL, 0.1))
    stop()
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)  # what the command left behind in its session
        except OSError:
            pass
    left = kill_left(d, owner)
    write_json(f"{d}/ended", {"time": time.time(), "rc": rc, "how": how, "killed_left": left})
    return rc


# ------------------------------------------------------------------------------------------------ commands
def status():
    os.makedirs(Q, exist_ok=True)
    server = read_json(f"{Q}/server.json") or {}
    with open(f"{Q}/server.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
            fcntl.flock(lock, fcntl.LOCK_UN)
        except BlockingIOError:
            running = True
    print(f"GPU queue {Q}: server " + (f"pid {server.get('pid')} running" if running else "NOT running (the next job handed in starts one)"))
    now, tickets = time.time(), live()
    for t in tickets:
        if t.finished:
            continue
        if t.started:
            state = f"running {span((now - t.started['time']) * SCALE)} of {span(t.limit)}"
        else:
            ahead, latest = outlook(t.n, t.kind, tickets, now)
            state = ("admitted, waits for the machine's lock" if t.granted else "waiting") + f"; {ahead} ahead, starts within {span(latest)}; limit {span(t.limit)}"
        print(f"  {t.n:5d}  {t.owner:14s} {t.kind:8s} handed in {clock(t.info['handed_time'])}  {state}")
    if not any(not t.finished for t in tickets):
        print("  empty")


def run_command(args):
    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args[:args.index("--")] else default

    if "--" not in args:
        sys.exit("gpuq.py run --owner O --kind timed|untimed --limit S [--what TEXT] [--log FILE] -- COMMAND...")
    argv = args[args.index("--") + 1:]
    owner, kind, limit = opt("--owner"), opt("--kind", "timed"), float(opt("--limit", OWN_DEFAULT))
    own_lock = "--own-lock" in args[:args.index("--")]
    if own_lock and kind != "untimed":
        sys.exit("gpuq.py run --own-lock: only an untimed job may take the machine's lock itself (shared)")
    if not owner or kind not in KINDS or not argv:
        sys.exit("gpuq.py run --owner O --kind timed|untimed --limit S [--what TEXT] [--log FILE] -- COMMAND...")
    what = opt("--what") or " ".join(argv)
    try:
        side = Side(owner, what)
    except Refused as e:
        say(f"REFUSED: {e}")
        return REFUSED
    place = Place(side, kind, limit, what, own_lock=own_lock)
    try:
        rc, ended = place.run(argv)
    except KeyboardInterrupt:
        say(f"ticket {place.n}: stopped with its command")
        return 143
    say(f"ticket {place.n} ended: {span(ended.get('gpu_s') or 0)} of GPU time, status {rc}" + ("" if ended.get("how") == "ended" else f" ({ended.get('how')})")
        + (f"; {ended['killed_left']} process(es) it left behind were killed" if ended.get("killed_left") else ""))
    log = opt("--log")
    if log:
        with open(log, "a") as f:
            f.write((f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {owner} ticket {place.n} {kind} handed {clock(place.handed)} queue {ended.get('queue_wait_s') or 0:.0f} s"
                     f" machine {ended.get('machine_wait_s') or 0:.0f} s gpu {ended.get('gpu_s') or 0:.0f} s of {limit:.0f} rc {rc} {ended.get('how')}: {what}")[:400] + "\n")
    side.close()
    return rc


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "serve":
        serve()
    elif command == "status":
        status()
    elif command == "stop":
        open(f"{Q}/stop", "w").close()
    elif command == "hold":
        rest = sys.argv[3:]
        sys.exit(hold(sys.argv[2], rest[1:] if rest[:1] == ["--"] else None))
    elif command == "run":
        sys.exit(run_command(sys.argv[2:]))
    else:
        sys.exit(__doc__.split("\n\n")[1])
