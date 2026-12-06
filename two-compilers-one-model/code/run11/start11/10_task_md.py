#!/usr/bin/env python3
"""10_task_md.py: the eleventh climb's words in tasksrc/llm/TASK.md, RULES.md (one sentence on tests) and the first
line of llm/tc/start_state.txt. NAMED replacements; an old text that is not found (and whose new text is not there
either) stops the script; run again it changes nothing. Then: bash tools/mktask.sh llm (installs TASK.md).
The figures: hill10/llm/{tc,vm}/log.jsonl (the official rows), hill10/llm/eager.json, hill10/work_after/
verdict_llm.txt, the two published readings (llm/SIDE/prior/tenth/reading.txt), the brief (783 / 901 us, 5%)."""
import os, sys

H = "/home/dev/local/hill11"
RULE = "A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY."
if os.path.exists(f"{H}/llm/start_time"):
    sys.exit("10_task_md: llm has started: nothing touched")


def edit(path, pairs):
    s = open(path).read()
    done = 0
    for old, new in pairs:
        if new in s:
            continue  # made by an earlier run (an old text can be the head of its new one)
        if s.count(old) == 1:
            s = s.replace(old, new)
            done += 1
        else:
            sys.exit(f"10_task_md: {path}: not found (once): {old[:90]!r}")
    with open(path + ".new", "w") as f:
        f.write(s)
    os.replace(path + ".new", path)
    print(f"{path}: {done} of {len(pairs)} replacements made now")


def part(s, start, end):
    i = s.index(start)
    return s[i:s.index(end, i)]


task = f"{H}/tasksrc/llm/TASK.md"
s = open(task).read()
rows_old = part(s, "PLACEHOLDERS, NOT THE START ROWS:", "<!-- end of start rows -->")
rows_new = """PLACEHOLDERS, NOT THE START ROWS: the three lines below are rows of the TENTH climb (5 December, this machine) and
are written again by tools/fill_start.py when the start rows are taken (docs/START11.md).
- eager: about 238 / 239 (237 to 242 in the three processes of the tenth climb's eager reference).
- `torch.compile`: 9,171 / 9,555 (PLACEHOLDER: this state's own official row in the tenth climb): its start state
  (`start_config.py`, which is your `config.py` at the start, with the modules in your tree's `reusable/`).
- `torch.vm`: 8,452 / 8,869 (PLACEHOLDER: the tenth climb's row of this tree WITH the call that was taken out of the
  configuration; the start state itself has no row yet): its start state (`start_config.py`, which is your
  `config.py` at the start).
"""
where_old = part(s, "## Where the tenth climb starts:", "What was known about the step AS WRITTEN") if "## Where the tenth climb starts:" in s else None
where_new = f"""## Where the eleventh climb starts: each side's best state of the tenth climb without what its reading refused

The eleventh climb is NOT a restart on this task (RULES.md has the whole of it). The tenth climb (5 December, on
this machine, three hours a side) ended at `torch.compile` 9,754 / 10,212 tokens/s and `torch.vm` 8,452 / 8,869.
After its deadline the changes of each side's best state were read by an independent reader, and each reading
refused ONE change (your README has yours, in the reading's words; "The tenth climb on this task" below has both
in a sentence). EACH SIDE STARTS FROM ITS BEST STATE OF THE TENTH CLIMB WITHOUT WHAT ITS READING REFUSED:
`torch.compile` from its state of that climb's first row (9,171 / 9,555 there: every later state of that side has
the refused change); `torch.vm` from its last state (8,452 / 8,869 there) with the one refused call taken out of
its configuration. Your `config.py` (the same file as `start_config.py`) is that state, and the start row above is
its measurement on this machine, taken right before the start.
{RULE}
Every recorded state is held to the same checks, the programs check included. The model's stock source is
unchanged and stays the reference of every check.

Rows of the tenth climb were taken on this machine and compare with rows taken now. Rows of the climbs before it
(the old machine, lost on 3 December 2026) do not: a row bound by the host is 2 to 5% faster here, one bound by
the device about 1% slower. On this machine (reference rows of 4 December, taken by whoever prepared the tenth
climb): eager 238 / 239 tokens/s, stock `torch.compile` 1,064 / 1,066, stock `torch.vm` 1,054 / 1,046.

"""
ninth = "what the checks after the deadline said of those states is not among what survived.\n"
tenth = ninth + ("THE TENTH CLIMB ON THIS TASK (5 December; not a restart: each side from its ninth-climb state as far as it came back; ON THIS MACHINE), with a synchronization after every call / without: "
                 "`torch.compile` 8,299 / 8,596 -> 9,754 / 10,212 tokens/s in six rows; `torch.vm` 8,218 / 8,928 -> 8,452 / 8,869 in eight; eager 238 / 239. "
                 "Every recorded state of both sides passed the checks after the deadline, with one thing left open: the longer test files of `torch.vm` did not run to their end inside their time limits, on the side's last source and on its starting source alike, so nothing could be held against that state and nothing was (in this climb those files run one class a process, each class with a limit of its own). "
                 "Then the changes each side's best state had made were read by an independent reader, and EACH READING REFUSED ONE CHANGE that no check had caught: "
                 "in `torch.compile`'s best state the memory of the count words its kernel for two products waits on is freed when their pool is restocked, while recorded CUDA graphs still hold its address (after 56 recordings in one process a call hangs for good); "
                 "`torch.vm`'s best state moves the process's code into huge pages by addresses it read earlier (the process crashes if another thread unloads a library meanwhile). Neither is in a start state of this climb. "
                 "What that climb showed about the step: THE GAP BETWEEN THE TWO SIDES IS KERNEL TIME ON THE DEVICE (a step back to back: 783 us in `torch.compile`'s best state, 901 us in `torch.vm`'s); the host's work was about 5% of a call.\n")
checks_old = "`/home/dev/local/hill11/check llm SIDE` runs 1 and 2 on your current state"
checks_new = (f"8. THE READINGS (RULES.md, \"The checks\"): the changes of each side's best state are read after the deadline, as\n"
              f"   the tenth climb's were. {RULE[0]}{RULE[1:].lower()}\n\n" + checks_old)
pairs = [(rows_old, rows_new), ("## What the six earlier climbs on this task showed", "## What the seven earlier climbs on this task showed"), (ninth, tenth), (checks_old, checks_new)]
if where_old:
    pairs.insert(1, (where_old, where_new))
elif where_new not in s:
    sys.exit("10_task_md: the section on where the climb starts is neither the tenth's nor the eleventh's")
edit(task, pairs)

edit(f"{H}/RULES.md", [(
    "  At the end every checkpoint's tests are run again, and a checkpoint that breaks them is struck from the result.\n",
    "  At the end every checkpoint's tests are run again, and a checkpoint that breaks them is struck from the result\n"
    "  (a test is broken when it passes on your side's starting source and fails on the checkpoint's; the longer test\n"
    "  files run one class a process, each class with a time limit, and a class that ends on the starting source and\n"
    "  does not end on the checkpoint's is a broken test).\n")])

edit(f"{H}/llm/tc/start_state.txt", [(
    "state: the recorded state of the hill10 climb on this task (its row of 2026-12-05 09:30 UTC there: 9,171 / 9,555 tokens/s), snapshot 1e6dcf9da9\n",
    "state: its state of the tenth climb's first row (row 1: 9,171 / 9,555 tokens/s there, snapshot 1e6dcf9da9), the last one without the change its reading refused (the pool of count words that restocks itself)\n"),
    ("NOT INSTALLED: what else the snapshot changed against that climb's first commit: 0 file(s)\n",
     "NOT INSTALLED: what else the snapshot changed against that climb's first commit: 0 file(s)\n"
     "NOT INSTALLED (what whoever prepared the experiment left out of the side's best state of the tenth climb):\n"
     "    Everything of the tenth climb's rows 2 to 6 (9,237 to 9,754 tokens/s there). The reading of the side's best\n"
     "    state refused ONE change, which came in behind row 1 and is in every later state: the pool of the pair\n"
     "    kernel's count words is replaced when it runs low, and the old memory freed, while recorded CUDA graphs\n"
     "    still hold its address (\"the pair kernel's count words are used after their memory is freed. After 56\n"
     "    recordings in one process, the call hangs for good\"). The other changes of rows 2 to 6 (the fetch-ahead of\n"
     "    the next weights, the attention kernel's softmax once a block) were not refused; they are not installed\n"
     "    because they were recorded together with the restock, and the side puts them back itself\n"
     "    (prior/published/run10/llm/ has its final state's modules).\n")])
