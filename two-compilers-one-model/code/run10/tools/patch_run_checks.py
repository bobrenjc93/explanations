"""patch_run_checks.py FILE: makes a task's acc/run_checks.py (the checks after the deadline) tell a job that THE
MACHINE'S MEMORY GUARD stopped from a job that ran. Called by tools/mktask.sh on the run_checks.py it has just
taken from the experiment before. New in hill9.

Why: every check job runs under tools/guard.py, which stops a command when the CONTAINER has more than half of its
memory in use, whoever holds it. In the eighth climb four shards of the longer test files were stopped so; each
left `rc 137` as its result, which counts as done (never run again), and acc/verdict.py then read "did not run to
the end" as the STATE's source failing its tests: a side's best state would have been struck for the machine's
memory. A check script stopped so leaves no output and was read as "the check does not run on this state".

What the lines do: a job that ended with status 137 whose log ends with the guard's line for the container's
memory, while the job itself held less than 40 GB, gets NO result file and the record `"error": "stopped by the
guard for the container's memory ..."` in jobs.jsonl. acc/verdict.py already takes a record with "error" as
"says nothing about the state, the check is still to run" (pending), and the next `run_all.sh` runs the job again.
A job that outgrew its own cap, or its time limit, is as before.

It refuses, changing nothing, a run_checks.py that does not have the places (exit 1; yolov3's is of an older form:
exit 3, said loudly, and tools/mktask.sh goes on); it does nothing to a file that has the lines."""
import sys

path = sys.argv[1]
s = open(path).read()
if "def memory_stop(" in s:
    print(f"{path}: the memory guard's stop is told apart already")
    sys.exit(0)
write = '''            if j["done"].endswith(".rc"):
                with open(j["done"], "w") as f:
                    f.write(f"{rc}\\n")
        except Exception as e:'''
before = "\n\ndef throttled_s():"
imports = "import json, os, subprocess, sys, threading, time\n"
if s.count(write) != 1 or s.count(before) != 1 or s.count(imports) != 1 or "t0, tries, error = time.time(), 1, None" not in s:
    print(f"patch_run_checks: {path} is not of the form this patch knows: NOT patched. A job the memory guard stops there counts as run: look for `\"rc\": 137` in acc/out/jobs.jsonl after the checks.")
    sys.exit(3)
s = s.replace(imports, imports + "import re\n", 1)
s = s.replace(before, '''

def memory_stop(log):
    """The job's log ends with the guard's line for the CONTAINER's memory (tools/guard.py: over half of it in use)
    while the job itself held little: the machine's doing, not the state's. Such a job has not run."""
    try:
        with open(log, errors="replace") as f:
            tail = f.read()[-4000:]
    except OSError:
        return False
    m = re.search(r"guard: stopped at ([\\d.]+) GB held, container at ([\\d.]+) of its limit", tail)
    return bool(m and float(m.group(1)) < 40.0 and float(m.group(2)) >= 0.5)
''' + before, 1)
s = s.replace(write, '''            if rc == 137 and memory_stop(j["log"]):  # no result: it is still to run (acc/verdict.py: an "error" says nothing about the state)
                error = "stopped by the guard for the container's memory, not its own: still to run"
            elif j["done"].endswith(".rc"):
                with open(j["done"], "w") as f:
                    f.write(f"{rc}\\n")
        except Exception as e:''', 1)
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: a job stopped by the memory guard for the container's memory is told apart (no result; still to run)")
