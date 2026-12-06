#!/usr/bin/env python3
"""13_timed_limit.py [--check]: THE TIMED PLACE OF AN OFFICIAL MEASUREMENT PER TASK (setup agent, 6 December).

Why. In a climb a take (one process's timing) is: settling (8 s at most), then each of the two forms in blocks of 8
calls until 6 s have gone, AT LEAST TWO BLOCKS, the second form behind one block that is not timed. On `llm` (a
call of milliseconds) that is 20 s at most, which is what measure.py's TAKE_NEEDS says and what the 90 s of three
processes were made for. On `seq2seq` a call of the program as written takes 0.37 s: two blocks are 5.9 to 6.2 s,
so a take is 23 s when two blocks pass the 6 s (a call slower than 0.375 s) and 29 s when a third is needed (a
call of 0.375 s or faster, down to about 0.35 s). MEASURED in untimed looks on the stock torch.compile state
(/home/dev/local/cfgloop/r31/setup/take_look/): takes of 23.0 to 23.8 s with blocks [2, 2] at 1,019 to 1,047 new
tokens/s, and 28.9 s with blocks [3, 3]; each behind an idle context of 1.5 s. Three of the first are 75 s, three
of the second 91 s: the stock state, whose call is at the edge (0.375 s = 1,047 new tokens/s), and every state up
to about 9% faster than eager could not be timed in 90 s, while SLOWER states (to 0.48 s a call) could.

THE THIRD JOB (the checks job: bench.py --phase checks --probes, an UNTIMED job, limit 300 s in a climb). MEASURED
on the stock torch.compile state from the side's cache as the start state's checks had left it (`run seq2seq tc
--gpu --untimed --limit 300 python seq2seq/bench.py --phase checks --probes --config seq2seq/tc/config.py --out
/home/dev/local/cfgloop/r31/setup/checks_look/checks_tc_1.json`, ticket 124, two cores): 4 min 41 s of GPU time
(model 7 s, references 8 s, first call 27 s, warm-up 34 s, results against eager 83 s, probes 118 s), everything
right. The builder's looks: 254 s (tc) and 223 s (vm). So the program AS WRITTEN uses 85 to 94% of that job's 300 s
with a filled cache, and a state that compiles a little more loses its official row to the limit.

What. tasks.json gets three keys for `seq2seq`: "timed_limit_s" (135: the limit of an official's timed job in a
climb, in place of 90), "checks_limit_s" (420: the checks job in a climb, in place of 300; the coordinator's 420
for `check`'s scripts is the same number for the same reason) and "take_needs_s" (30: what a take needs left in
the timed place, in place of 20);
measure.py reads them (a task without them has 90 and 20, as before: `llm` is unchanged); RULES.md and seq2seq's
TASK.md say it. A quick look's 45 s stay (one process: one take). Outside a climb nothing changes (600 s).

(Third part, lower down in this file: bench.py's "settled" is None where it cannot be told.)

To take the LIMITS back: delete the three keys from tasks.json, `cp work_setup/start11/before_timed_limit/RULES.md RULES.md`,
`cp work_setup/start11/before_timed_limit/TASK.md tasksrc/seq2seq/TASK.md`, `bash tools/mktask.sh seq2seq`
(measure.py may stay: without the keys it is the old limits).

--check: says which of the texts are not as this script writes them, changes nothing."""
import json, sys

H = "/home/dev/local/hill11"
CHECK = "--check" in sys.argv
LIMIT, NEEDS, CHECKS = 135, 30, 420
differ = []


def edit(path, pairs):
    text = open(path).read()
    new = text
    for old, to in pairs:
        if to in new:
            continue
        if new.count(old) != 1:
            sys.exit(f"13_timed_limit.py: {path}: expected once, found {new.count(old)} times: {old[:90]!r}")
        new = new.replace(old, to)
    if new != text:
        differ.append(path)
        if not CHECK:
            open(path, "w").write(new)


tasks_path = f"{H}/tasks.json"
tasks_text = open(tasks_path).read()
tasks = json.loads(tasks_text)
if (tasks["seq2seq"].get("timed_limit_s"), tasks["seq2seq"].get("take_needs_s"), tasks["seq2seq"].get("checks_limit_s")) != (LIMIT, NEEDS, CHECKS):
    edit(tasks_path, [('"check_limit_s": 420, "start": "stock"}', f'"check_limit_s": 420, "timed_limit_s": {LIMIT}, "take_needs_s": {NEEDS}, "checks_limit_s": {CHECKS}, "start": "stock"}}')])

edit(f"{H}/measure.py", [
    ("  timed     a TIMED job (alone on the GPU, at most 90 s): the processes",
     "  timed     a TIMED job (alone on the GPU, at most 90 s; hill11: or the task's \"timed_limit_s\" of tasks.json):\n            the processes"),
    ("for an official (hill7: 300) and 300 for a quick look, timed 90 (45 for a quick look), checks 300. While no task is",
     "for an official (hill7: 300) and 300 for a quick look, timed 90 (45 for a quick look), checks 300. New in hill11: a\n"
     "task of tasks.json may name \"timed_limit_s\" (an official's timed job in a climb, in place of 90), \"take_needs_s\"\n"
     "(what a take needs left in the timed place, in place of the settling's cap + two boxes = 20) and \"checks_limit_s\"\n"
     "(the checks job in a climb, in place of 300): `seq2seq` has 135, 30 and 420, because a call there takes 0.37 s as\n"
     "written and a form is at least two blocks of 8 calls, so that a take is 23 to 30 s there, and the checks job of the\n"
     "program as written took 281 of the 300 s (work_setup/start11/13_timed_limit.py has the measurements). While no task is"),
    ('LIMIT = {"prepare": 300.0, "timed": 90.0 if args.official or side == "eager" else 45.0, "checks": 300.0, "eager": 300.0} if CLIMB',
     'LIMIT = {"prepare": 300.0, "timed": float(TASKS[task].get("timed_limit_s", 90)) if args.official or side == "eager" else 45.0, "checks": float(TASKS[task].get("checks_limit_s", 300)), "eager": 300.0} if CLIMB'),
    ('TAKE_NEEDS = TAKE["settle_cap_s"] + 2 * TAKE["box_s"]  # a take is not started with less than this left in the timed place',
     'TAKE_NEEDS = TAKE["settle_cap_s"] + 2 * TAKE["box_s"]  # a take is not started with less than this left in the timed place\n'
     'if CLIMB and "take_needs_s" in TASKS[task]:  # a task whose calls are long (a form is at least two blocks of calls, whatever the box)\n'
     '    TAKE_NEEDS = float(TASKS[task]["take_needs_s"])'),
])

edit(f"{H}/RULES.md", [
    ("the timing cores and timed one after the other (GPU alone, at most 90 s: only the timing needs it alone), one more",
     f"the timing cores and timed one after the other (GPU alone, at most 90 s, on task `seq2seq` {LIMIT} s: only the timing\n  needs it alone), one more"),
    ("  45 s), the same for both sides, because every side behind you waits at most that long. The three processes are",
     f"  45 s), the same for both sides, because every side behind you waits at most that long. ON TASK `seq2seq` THE\n"
     f"  TIMED JOB HAS {LIMIT} s in place of 90 AND THE THIRD JOB {CHECKS} s in place of 300, for both sides alike: a call\n"
     f"  takes about 0.37 s there as the program is written and a timing is at least two blocks of 8 calls in each of its\n"
     f"  two forms, so that one process's timing takes 23 to 30 s there, where it takes 20 s at most on `llm`; and the\n"
     f"  third job (the results against eager and the probes) took 4 min 41 s of its 5 minutes on the program as written\n"
     f"  under `torch.compile`'s stock configuration. The three processes are"),
    ("  to be timed in 90 s, gets a row that says so and does not count.",
     f"  to be timed in its 90 s ({LIMIT} s), gets a row that says so and does not count."),
])

edit(f"{H}/tasksrc/seq2seq/TASK.md", [
    ("of it; `task_common.py` beside it has the model, the prompts and the rule below.\n",
     "of it; `task_common.py` beside it has the model, the prompts and the rule below.\n\n"
     f"The timed job of an official measurement has {LIMIT} s on this task (RULES.md, \"Measuring\": 90 s on `llm`), for both\n"
     "sides alike: at 0.37 s a call one process's timing (it settles for 8 s at most, then each of the two forms runs\n"
     "in blocks of 8 calls, at least two, until 6 s have gone) takes 23 to 30 s, and three processes are timed one\n"
     "after the other. A state whose call takes more than about 0.8 s (under half of eager's speed) is too slow to be\n"
     "timed there; a quick look's timed job is 45 s (one process). In the 8 s of settling a callable whose call takes\n"
     "over a quarter of a second does not come round the sixteen batches twice, so whether it had levelled off cannot\n"
     "be told: such a row's `settled` is null (not judged), and `measure` says NOT STEADY only where it was judged.\n"
     f"The third job of an official measurement (the results against eager and the probes) has {CHECKS} s on this task\n"
     "(300 s on `llm`): on the program as written it took 4 min 14 s to 4 min 41 s under `torch.compile`'s stock\n"
     "configuration and 3 min 43 s under `torch.vm`'s, each with a filled compile cache.\n"),
])

# "settled" WHERE IT CANNOT BE TOLD. A take's settling compares the last 16 calls with the 16 before them (the
# sixteen batches differ in length, so only whole rounds compare); under a climb's cap of 8 s a call of more than a
# quarter of a second does not come round twice (23 calls at stock speed), and bench.py said "settled": false, for
# which measure.py prints "NOT STEADY: ... the number is of a state in motion" on EVERY official row of the task.
# Now None (not judged) when the cap came before two rounds; True and False as before otherwise.
edit(f"{H}/tasksrc/seq2seq/bench.py", [
    ('                out["settle_calls"], out["settle_s"], out["settled"] = len(times), elapsed, len(times) >= 2 * C.POOL and steady(times, 16)\n',
     '                # "settled" is None where it cannot be told: the cap came before the batches had come round twice (a call of\n'
     '                # over a quarter of a second under a climb\'s cap of 8 s); measure.py says NOT STEADY for False alone.\n'
     '                out["settle_calls"], out["settle_s"], out["settled"] = len(times), elapsed, steady(times, 16) if len(times) >= 2 * C.POOL else None\n'),
])
edit(f"{H}/tasksrc/seq2seq/acc/common.py", [
    ('    return {"settle_calls": len(times), "settle_s": elapsed, "settled": len(times) >= 2 * POOL and steady(times, 16)}\n',
     '    return {"settle_calls": len(times), "settle_s": elapsed, "settled": steady(times, 16) if len(times) >= 2 * POOL else None}  # None: the cap came before two rounds (bench.py)\n'),
])

print(("these differ from what this script writes: " if CHECK else "written: ") + (", ".join(differ) or "none"))
