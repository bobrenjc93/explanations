#!/bin/bash
# holders.sh: who HOLDS and who WAITS FOR the machine's GPU lock (this directory's gpu_timed.lock), read from the
# process table. It takes no lock and changes nothing. Exit status: 0 nobody holds it or waits for it; 1 somebody does.
# New in hill10 (5 December): on that day timed jobs of the queue waited 5 to 15 minutes while test lanes of the
# machine's other work held the lock shared (gpu_shared.sh), and untimed jobs then waited behind the timed one
# (gpu_shared.sh gives way to a file in gpu_want/). A climb is started only when this prints "free".
#   holds shared      a `flock -s LOCK COMMAND` that has started its COMMAND (an untimed job, a test lane)
#   holds exclusive   a gpu_excl.sh whose command runs (a timed job)
#   waits             a flock that has no command yet; a gpu_shared.sh that gives way to a timed job that wants the lock
# hill11 (the eleventh climb): the lock is THE MACHINE'S, /home/dev/local/hill10/machine/gpu_timed.lock (work_setup/start11/02_lock.sh),
# taken through the scripts of that directory (the machine's other work) or of this one (the eleventh's queue): both are looked for.
exec python3 -I - /home/dev/local/hill10/machine/gpu_timed.lock "$(dirname "$(readlink -f "$0")")" <<'PY'
import os, subprocess, sys

lock = sys.argv[1]
dirs = (lock.rsplit("/", 1)[0], sys.argv[2])
rows = [r.split(None, 3) for r in subprocess.run(["ps", "-eo", "pid,ppid,etimes,args"], capture_output=True, text=True).stdout.split("\n")[1:] if len(r.split(None, 3)) == 4]
kids = {}
for pid, ppid, age, args in rows:
    kids.setdefault(ppid, []).append((pid, args))
found = []
for pid, ppid, age, args in rows:
    mine = kids.get(pid, [])
    if args.startswith(f"flock -s {lock} "):
        what = args[len(f"flock -s {lock} "):]
        found.append(("HOLDS shared   " if mine else "waits (shared) ", pid, age, what))
    elif "gpu_excl.sh " in args and args.split()[0].endswith("bash") and any(d in args for d in dirs):
        waiting = any(a.startswith("flock -x") for _, a in mine)
        found.append(("waits (EXCLUSIVE: untimed jobs give way to it)" if waiting else "HOLDS EXCLUSIVE", pid, age, args.split("gpu_excl.sh ", 1)[1]))
    elif "gpu_shared.sh " in args and args.split()[0].endswith("bash") and any(d in args for d in dirs):
        found.append(("waits (shared: gives way to a timed job)", pid, age, args.split("gpu_shared.sh ", 1)[1]))
want = sorted(os.listdir(os.path.join(os.path.dirname(lock), "gpu_want"))) if os.path.isdir(os.path.join(os.path.dirname(lock), "gpu_want")) else []
if not found and not want:
    print(f"free: nobody holds {lock} or waits for it")
    sys.exit(0)
for how, pid, age, what in sorted(found, key=lambda f: (not f[0].startswith("HOLDS"), -int(f[2]))):
    print(f"{how}  pid {pid}, {int(age) // 60} min {int(age) % 60:02d} s: {what[:150]}")
if want:
    print(f"gpu_want/: {', '.join(want)} (a timed job that wants the lock: untimed jobs wait while a file here is younger than 30 minutes)")
sys.exit(1)
PY
