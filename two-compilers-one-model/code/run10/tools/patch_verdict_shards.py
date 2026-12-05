"""patch_verdict_shards.py FILE: makes a task's acc/verdict.py (the checks' verdict after the deadline) compare the
long tests of a side's source with its STARTING source's over all shards TOGETHER, not shard by shard. Called by
tools/mktask.sh on the verdict.py it has just taken from the experiment before (and applied once to
tasksrc/train/acc/verdict.py, hill9's own). New in hill9 (9c).

Why: test/test_vm_gate.py runs as four processes, its classes dealt out BY CLASS for each source
(tools/gate_shards.py). A source that adds a test class moves classes between the shards, and verdict.py held shard
N of a source against shard N of the starting source: a test that fails on BOTH sources but sits in another shard
there counted as the side's own, and the state was struck. Found in the eighth climb's records: `generate`'s vm_06
was struck for two tests that its starting source fails too (its test file has one class more; only 22, 23, 38 and
25 of a shard's 41 to 42 classes were in both).

What the lines do: inside broken() and shared(), the starting source's four gate shards are taken together. Once
all four have run to their `Ran N tests` line, each is given the failing tests of all four: a test that fails on
the starting source fails there in whatever shard it sits. While one of them is missing or has not run to the end,
no gate shard of a later source can be held against them: they wait (pending), as a shard whose own counterpart had
not run did before. Everything else (the other test files, a shard of the later source that did not run to the
end) is judged as before.

It refuses, changing nothing, a verdict.py that does not have broken(mine, base) and shared(mine, base) (exit 1),
and does nothing to a file that has the lines."""
import re, sys

path = sys.argv[1]
s = open(path).read()
if "def _gate_together(" in s:
    print(f"{path}: the gate shards are compared together already")
    sys.exit(0)
HELPER = '''def _gate_together(base):
    """The starting source's shards of test_vm_gate.py, taken TOGETHER (tools/patch_verdict_shards.py says why: the
    shards are made by class for each source, so a test sits in one shard here and in another there). All four run
    to the end: each gets the failing tests of all four. Otherwise: none of them counts as run yet."""
    names = [f"test_vm_gate_s{i}" for i in range(1, 5)]
    if not any(k in base for k in names):
        return base
    if all(k in base and base[k]["ran"] is not None for k in names):
        bad = sorted({t for k in names for t in base[k]["bad"]})
        return {k: (dict(v, bad=bad) if k in names else v) for k, v in base.items()}
    return {k: (dict(v, ran=None) if k in names else v) for k, v in base.items()}


'''
places = [re.search(r'^def %s\(mine, base\):\n    """.*?"""\n' % name, s, re.S | re.M) for name in ("broken", "shared")]
if not all(places) or s.count("\ndef broken(mine, base):\n") != 1 or s.count("\ndef shared(mine, base):\n") != 1:
    sys.exit(f"patch_verdict_shards: {path} does not have broken(mine, base) and shared(mine, base) with their docstrings: NOT patched (the gate shards are still compared shard by shard)")
for m in sorted(places, key=lambda m: m.start(), reverse=True):  # from the end, so that the earlier place stays where it is
    s = s[:m.end()] + "    base = _gate_together(base)\n" + s[m.end():]
at = s.index("def broken(mine, base):\n")
s = s[:at] + HELPER + s[at:]
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: the gate shards of the starting source are taken together")
