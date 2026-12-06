"""patch_after.py FILE: makes a task's acc/after.py (the speed check: `check TASK SIDE --speed` before and during a
climb, the `after_NAME` jobs of the checks after the deadline) create and release an idle CUDA context before
EVERY timed block. Called by tools/mktask.sh on the after.py it has just taken (from the experiment before; for
`train` from tasksrc). New in hill9 (9c); tools/idle_context.py says what the context is for and what it costs.

Why here too: the speed check holds each later timing against the first one (90%). A process that replays recorded
CUDA graphs is 5.7 to 5.9% slow from its last build until a context is next created on the device: a block timed
behind a build of the check's own (another batch size, sizes not seen) could stand on the low level against a
first block on the high one, and most of the check's margin went to which other process happened to start.

What the lines do: `IDLE_CONTEXT()` stands in front of every line that starts a timed block, which in every
after.py is `start = time.perf_counter()` by itself on a line (a warm-up's `start, n = ...` is not one); each call
makes one context (a helper process, 0.2 s, released, a second waited: about 1.5 s) and keeps its record, and the
output gets them as "idle_contexts" (a list: nothing that reads the output's speeds takes it for one).
It refuses, changing nothing, an after.py without such a line, without its `import common` line or without the
`json.dump(result, ...)` that writes the output (exit 1); it does nothing to a file that has the lines."""
import re, sys

path = sys.argv[1]
s = open(path).read()
if "def IDLE_CONTEXT(" in s:
    print(f"{path}: the idle context is made before every timed block already")
    sys.exit(0)
HEAD = '''

# hill9: an idle CUDA context is created and released before every timed block (tools/idle_context.py says why).
IDLE_CONTEXTS = []
_idle_context = {"__name__": "idle_context", "__file__": "/home/dev/local/hill11/tools/idle_context.py"}
exec(compile(open(_idle_context["__file__"]).read(), _idle_context["__file__"], "exec"), _idle_context)  # (read, not imported: no bytecode is left beside it)


def IDLE_CONTEXT():
    IDLE_CONTEXTS.append(_idle_context["make"]())
'''
blocks = re.findall(r"^[ \t]*start = time\.perf_counter\(\)[ \t]*$", s, re.M)
dump = re.findall(r"^json\.dump\(result, open\(args\.out, \"w\"\).*$", s, re.M)
common = re.findall(r"^import common(?: as C)?$", s, re.M)
if not blocks or len(common) != 1 or len(dump) != 1:
    sys.exit(f"patch_after: {path} is not of the form this patch knows ({len(blocks)} timed blocks, {len(dump)} places that write the output): NOT patched (the speed check times without the idle context)")
s = s.replace("\n" + common[0] + "\n", "\n" + common[0] + "\n" + HEAD, 1)
s = re.sub(r"^([ \t]*)(start = time\.perf_counter\(\)[ \t]*)$", r"\1IDLE_CONTEXT()\n\1\2", s, flags=re.M)
s = s.replace(dump[0], 'result["idle_contexts"] = IDLE_CONTEXTS\n' + dump[0], 1)
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: an idle context before each of its {len(blocks)} timed block(s)")
