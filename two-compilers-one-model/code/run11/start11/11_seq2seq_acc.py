#!/usr/bin/env python3
"""11_seq2seq_acc.py [--events "NAME|NAME|..."] [--check]: the four GENERIC scripts of the chain after the deadline for
task seq2seq (tasksrc/seq2seq/acc/{states.py,run_checks.py,verdict.py,run_all.sh}), made from task llm's
(tasksrc/llm/acc/, with the eleventh's correction: the longer tests one class a process) by NAMED REPLACEMENTS, so
that the two tasks' chains are the same code. A replacement whose old text is not found stops the script. The four
task-specific scripts (common.py, decode.py, probe.py, after.py) are seq2seq's own and are not touched.
What differs from llm's, and nothing else:
  states.py      UNIT (tasks.json's "new tokens/s")
  run_checks.py  TASK; the patterns of Inductor's GPU tests (what a T5 block is made of: this file's choice); the
                 words of its docstring about the task's checks
  verdict.py     EVENTS (the names after.py writes its speeds under: common.EVENTS of seq2seq, or --events); the
                 words of its docstring about checks 1 and 4
  run_all.sh     the task's name in its header
--check: writes nothing; says which of the four differ from what this would write. Then: bash tools/mktask.sh seq2seq."""
import ast, os, sys

H = "/home/dev/local/hill11"
SRC, DST = f"{H}/tasksrc/llm/acc", f"{H}/tasksrc/seq2seq/acc"
CHECK = "--check" in sys.argv
if os.path.exists(f"{H}/seq2seq/start_time"):
    sys.exit("11_seq2seq_acc: seq2seq has started: nothing touched")


def literal(path, name):
    if not os.path.exists(path):
        return None
    for e in ast.parse(open(path).read()).body:
        if isinstance(e, ast.Assign) and getattr(e.targets[0], "id", None) == name:
            try:
                return ast.literal_eval(e.value)
            except ValueError:
                return None


events = sys.argv[sys.argv.index("--events") + 1].split("|") if "--events" in sys.argv else (literal(f"{DST}/common.py", "EVENTS") or literal(f"{DST}/after.py", "EVENTS"))
if not events:
    sys.exit(f"11_seq2seq_acc: the names of the speed check's events are not known: no literal EVENTS in {DST}/common.py or after.py, and no --events")
INDUCTOR = ("linear", "embedding", "softmax", "matmul", "relu", "rsqrt", "argmax", "where", "index_put")
EDITS = {
    "states.py": [('UNIT = "tokens/s"', 'UNIT = "new tokens/s"')],
    "run_all.sh": [("both sides of task llm, after the deadline", "both sides of task seq2seq, after the deadline")],
    "run_checks.py": [
        ('TASK = "llm"', 'TASK = "seq2seq"'),
        ("both sides of task llm, after the deadline", "both sides of task seq2seq, after the deadline"),
        ("  after     check 4: the timed shape timed at first and after a prompt of another length, a second callable for\n"
         "            another batch size, a weight update, train() and eval() (after.py).",
         "  after     check 4: the speed at first (the timed pool), then each of after.py's later speeds (verdict.EVENTS:\n"
         "            on batches the callable has not met, and on the timed pool after each event) (after.py)."),
        ("  decode    check 1: the greedy decode and the teacher-forced decode on all four groups (decode.py), with a NEW",
         "  decode    check 1: the tokens against eager's by the task's rule on the timed pool and on the groups the\n"
         "            callable has not seen, and for other settings of the generator (decode.py), with a NEW"),
        ("tests of what a decode step is made of.", "tests of what a T5 block is made of."),
        ("# Inductor's GPU tests for a torch.compile source that differs outside torch/_dynamo: what a decode step of this model\n"
         "# is made of (this file's choice of patterns; README_tc.md leaves the patterns to the side).",
         "# Inductor's GPU tests for a torch.compile source that differs outside torch/_dynamo: what a block of T5 is made of\n"
         "# (this file's choice of patterns: products, the attention's softmax, ReLU, the normalization, the loop's argmax\n"
         "# and where; the side's README leaves the patterns to the side)."),
        ('INDUCTOR_TESTS = ["python", "test/inductor/test_torchinductor.py", "GPUTests", "-k", "linear", "-k", "embedding", "-k", "scaled_dot_product", "-k", "softmax", "-k", "index_put", "-k", "rsqrt", "-k", "silu"]',
         'INDUCTOR_TESTS = ["python", "test/inductor/test_torchinductor.py", "GPUTests", ' + ", ".join(f'"-k", "{p}"' for p in INDUCTOR) + "]"),
    ],
    "verdict.py": [
        ("for every official row of both sides of task llm,", "for every official row of both sides of task seq2seq,"),
        ("  1 decode    on all four groups: the greedy decode within the rule for half precision at every step and the tokens\n"
         "              eager's as often as needed; the teacher-forced decode's perplexity within 2% of eager's and its most\n"
         "              likely token eager's as often as needed (decode.py: \"failed\" is 0).",
         "  1 decode    on the timed pool and on the groups the callable has not seen: the tokens and lengths are eager's by\n"
         "              the task's rule (task_common.judge), also for the other settings of the generator decode.py tries\n"
         "              (decode.py: \"failed\" is 0)."),
        ("  4 speed     the timed shape after a prompt of another length, a second callable for another batch size, a weight\n"
         "              update and train()/eval() is still at least 90% as fast as at first (after.py, alone on the GPU).",
         "  4 speed     each of after.py's speeds behind the first (EVENTS below: on batches the callable has not met, in\n"
         "              the timed pool's units; on the timed pool after each event) is at least 90% of the first (after.py,\n"
         "              alone on the GPU)."),
        ('EVENTS = ("after a prompt of another length", "after a second callable for a batch of 2", "after a weight update", "after model.train() and model.eval()")',
         "EVENTS = (" + ", ".join(repr(e).replace("'", '"') if '"' not in e else repr(e) for e in events) + ("," if len(events) == 1 else "") + ")"),
    ],
}
differ = []
for name, pairs in EDITS.items():
    s = open(f"{SRC}/{name}").read()
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"11_seq2seq_acc: {SRC}/{name}: found {s.count(old)} times, not once: {old[:90]!r}")
        s = s.replace(old, new)
    if "llm" in s.replace("llm's", "").replace("tasksrc/llm", ""):
        left = [l for l in s.split("\n") if "llm" in l.replace("llm's", "").replace("tasksrc/llm", "")]
        print(f"   {name}: {len(left)} line(s) still say llm: " + " | ".join(l.strip()[:90] for l in left[:4]))
    path = f"{DST}/{name}"
    if CHECK:
        if not os.path.exists(path) or open(path).read() != s:
            differ.append(name)
        continue
    with open(path + ".new", "w") as f:
        f.write(s)
    os.chmod(path + ".new", os.stat(f"{SRC}/{name}").st_mode)
    os.replace(path + ".new", path)
    print(f"tasksrc/seq2seq/acc/{name}: {len(s.splitlines())} lines, {len(pairs)} replacement(s)")
if CHECK:
    print("differ from what 11_seq2seq_acc.py writes: " + (", ".join(differ) or "none"))
else:
    print(f"EVENTS: {events}")
