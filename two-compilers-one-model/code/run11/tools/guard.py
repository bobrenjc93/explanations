#!/usr/bin/env python3
"""guard.py CAP_GB LIMIT_S COMMAND...: runs a command in a session of its own and stops ALL of it (the whole
session, not only this wrapper) when it has run LIMIT_S seconds, when it holds more than CAP_GB, when the container
has more than half of its memory in use (page cache not counted), or when this wrapper is told to stop (SIGTERM,
SIGINT, SIGHUP). If the wrapper itself is killed outright, the command is killed with it. Exit status: the
command's; 124 after the time limit; 137 after the memory stop; 143 when told to stop.

Why: a time limit that stops only a wrapper leaves the process it started running, with no lock, on the timing
cores and the GPU (it happened after the fourth climb).
Unchanged from hill6. In hill7 the GPU-time limit of a job is the queue's (tools/gpuq.py); this guard's own time limit
is set behind it, and its memory limits are what it is still there for."""
import ctypes, importlib.util, os, signal, subprocess, sys, time

spec = importlib.util.spec_from_file_location("tb_guard", "/home/dev/local/hill11/machine/tb_guard_copy.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)
cap, limit = float(sys.argv[1]) * (1 << 30), float(sys.argv[2])


def with_parent():
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: killed when the wrapper dies


process = subprocess.Popen(sys.argv[3:], start_new_session=True, preexec_fn=with_parent)


def stop_all():
    """The whole session of the command: asked to end, then killed."""
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        end = time.time() + wait
        while time.time() < end and process.poll() is None:
            time.sleep(0.1)
    process.wait()


def told(signum, frame):
    stop_all()
    sys.exit(143)


for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, told)
start, peak = time.time(), 0
while process.poll() is None:
    time.sleep(1)
    held = tb.resident(process.pid)
    peak = max(peak, held)
    if held > cap or tb.memory_in_use() > 0.5:
        print(f"guard: stopped at {held / (1 << 30):.1f} GB held, container at {tb.memory_in_use():.2f} of its limit", file=sys.stderr, flush=True)
        stop_all()
        sys.exit(137)
    if time.time() - start > limit:
        print(f"guard: stopped after {limit:.0f} s (the time limit); the whole session of the command is stopped", file=sys.stderr, flush=True)
        stop_all()
        sys.exit(124)
try:
    os.killpg(process.pid, signal.SIGKILL)  # what the command left behind in its session
except (ProcessLookupError, PermissionError):
    pass
print(f"guard: peak {peak / (1 << 30):.1f} GB", file=sys.stderr)
sys.exit(process.returncode)
