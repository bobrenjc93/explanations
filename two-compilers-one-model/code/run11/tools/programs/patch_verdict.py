#!/usr/bin/env python3
"""patch_verdict.py FILE: holds a task's acc/verdict.py (the checks' verdict after the deadline) to THE PROGRAMS
CHECK. Called by tools/mktask.sh on the verdict.py it has just taken; mktask.sh refuses the task when this ends
with another status than 0.

What a verdict.py must do with the programs check (RULES.md, "The checks": a state that changes the compiler and
fails one program is struck):
  - for every state that changed the compiler (states.py: "changed_compiler"), read TASK/acc/out/programs_NAME.json,
    the file tools/programs/states.py (both parts, tools/after.sh step 1) or run_checks.py's job `programs_NAME`
    (the announced part) writes: {"failed": N, "counts": {...}, "programs": {name: {"outcome": ...}}};
  - "failed" > 0: the state is `fail`, with the programs that are WRONG;
  - no file: the check is still to run (or could not run): the state is not `pass`.

This file CHANGES NOTHING. The verdict.py of this experiment (tasksrc/llm/acc/verdict.py, rewritten on 4 December
2026) has the check in it: a function programs(s) that does the three things above, called for the states that
changed the compiler. A file that has it is said to have it (exit 0). A file that does not is REFUSED, loudly
(exit 1), with what is missing: the lines are to be written into it by hand after tasksrc/llm/acc/verdict.py's
(`def programs(s)` and the place that calls it), because the verdict.py of the experiment before, which the lost
patch_verdict.py of the ninth climb changed, is not there to patch against.
"""
import re
import sys

if len(sys.argv) != 2:
    sys.exit("patch_verdict.py FILE")
path = sys.argv[1]
try:
    with open(path) as f:
        s = f.read()
except OSError as e:
    sys.exit(f"patch_verdict: {path} cannot be read ({e}): NOT held to the programs check")
try:
    compile(s, path, "exec")
except SyntaxError as e:
    sys.exit(f"patch_verdict: {path} is not Python ({e}): NOT held to the programs check")
m = re.search(r"^def programs\(s\):\n(.*?)(?=^\S)", s, re.S | re.M)
body = m.group(1) if m else ""
missing = []
if not m:
    missing.append("a function `programs(s)` (the programs check of one state)")
else:
    if not re.search(r"programs_\{[^}]*\}\.json", body):
        missing.append("programs(s) does not read TASK/acc/out/programs_NAME.json")
    if '"WRONG"' not in body and "'WRONG'" not in body:
        missing.append('programs(s) does not look for programs whose "outcome" is "WRONG"')
    if "failed" not in body or '"fail"' not in body:
        missing.append('programs(s) does not make a state with "failed" > 0 a `fail`')
    if "still to run" not in body:
        missing.append("programs(s) does not hold a state without a result back (`still to run`)")
calls = [c for c in re.finditer(r"\bprograms\((\w+)\)", s) if not s[:c.start()].endswith("def ")]
if m and not calls:
    missing.append("programs(s) is never called")
if m and "changed_compiler" not in s:
    missing.append('nothing asks a state for "changed_compiler" (the states the check is run on)')
if missing:
    print(f"patch_verdict: {path} does NOT judge the programs check:", file=sys.stderr)
    for line in missing:
        print(f"    {line}", file=sys.stderr)
    print("    (nothing was changed; tasksrc/llm/acc/verdict.py has the lines: `def programs(s)` and the place that calls it)", file=sys.stderr)
    sys.exit(1)
print(f"{path}: the programs check is judged already (programs(s), called {len(calls)} time(s)); nothing changed")
