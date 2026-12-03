"""idle_context.py: the idle CUDA context the harness creates and releases before every timed block, for both
sides alike, so that no measurement depends on which other process happened to start. New in hill9 (9c).

Why (found on 2 December; /home/dev/local/cfgloop/v4/core/handover/levels1.md): a process that replays recorded
CUDA graphs (torch.vm's regions; torch.compile's CUDA graph trees and whatever records the same way) runs the gaps
between a replay's kernels slow, 5.7 to 5.9% on the decoding recipe, from its last build until a CUDA context is
next CREATED on the device. A context that already exists, or a parked sibling, does not count. In the eighth
climb every timed process happened to be fast (some other job had started behind its build); nothing arranged it.

make() does what tools/hold.py does by itself (the driver's library alone, no torch: a bare context made, held
0.2 s, destroyed; about 520 MiB of device memory while it lives) in a helper process, then waits one second, and
returns what happened as a record. It is called
  by measure.py   for every timed process (official rows, the start rows, quick looks, references on another
                  tree) between its `ready` and its first take, the process awake (tools/hill_gate.py: the word
                  "awake"); the records are the row's field `idle_context`, one per process: not a stray, not a
                  disturbance;
  by acc/after.py the speed check of `check --speed` and of the checks after the deadline, before every timed
                  block (tools/patch_after.py puts the call in when tools/mktask.sh installs the script); the
                  records are its output's field `idle_contexts`.
The eager reference is not given one: an eager process has no gate between its build and its timing, and replays
no recorded graph.
A helper that cannot be made (no driver, a status that is not 0, 30 s) is recorded with "ok": false and the
measurement goes on: the row says so, and its number may be on the low level.
HILL_DRY=1 (a dry run: tools/gpuq.py): a stand-in that sleeps and touches no driver; the same record, "dry": true."""
import os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
HOLD_S, WAIT_S = 0.2, 1.0
NEEDS_S = 3.0  # what a timed place must have left for it: about 0.3 s to make, 0.2 s held, a second waited
STAND_IN = ("import os, sys, time\nout, seconds, scale = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])\nt0 = time.time()\ntime.sleep(0.3 / scale)\nt1 = time.time()\n"
            "open(out, 'a').write(f'bare pid {os.getpid()} wanted {t0:.3f} made {t1:.3f} rc {[0, 0, 0]}\\n')\ntime.sleep(seconds)\n"
            "open(out, 'a').write(f'bare pid {os.getpid()} destroyed {time.time():.3f} rc 0\\n')\n")


def make(hold_s=HOLD_S, wait_s=WAIT_S):
    """One idle context: made, held HOLD_S, released, then WAIT_S waited. Returns the record."""
    dry = bool(os.environ.get("HILL_DRY"))
    scale = float(os.environ.get("HILL_DRY_SCALE") or 1.0) if dry else 1.0
    start = time.time()
    record = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start)), "hold_s": hold_s, "wait_s": wait_s, "ok": False}
    if dry:
        record["dry"] = True
    fd, path = tempfile.mkstemp(prefix="idle_context_", suffix=".txt")
    os.close(fd)
    try:
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES" or dry}
        command = ([sys.executable, "-I", "-c", STAND_IN, path, str(hold_s / scale), str(scale)] if dry else ["python3", "-I", f"{HERE}/hold.py", path, str(hold_s)])
        ran = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        words = [line.split() for line in open(path).read().splitlines()]
        made = next((w for w in words if "made" in w), None)
        gone = next((w for w in words if "destroyed" in w), None)
        if made:
            record["pid"] = int(made[2])
            record["make_s"] = round(float(made[made.index("made") + 1]) - float(made[made.index("wanted") + 1]), 3)
            record["rc"] = [int(v.strip("[],")) for v in made[made.index("rc") + 1:]]
        if made and gone:
            record["lived_s"] = round(float(gone[gone.index("destroyed") + 1]) - float(made[made.index("made") + 1]), 3)
            record["destroy_rc"] = int(gone[gone.index("rc") + 1])
        record["ok"] = bool(made and gone and ran.returncode == 0 and not any(record["rc"]) and record["destroy_rc"] == 0)
        if not record["ok"]:
            record["error"] = (f"status {ran.returncode}; " + (ran.stderr or "").strip()[-200:]).strip("; ")
    except Exception as e:  # the helper never stops a measurement
        record["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    time.sleep(wait_s / scale)
    record["total_s"] = round(time.time() - start, 3)
    return record


if __name__ == "__main__":
    import json

    print(json.dumps(make()))
