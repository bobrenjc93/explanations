#!/usr/bin/env python3
"""09_prior_readmes.py: README.md of the four prior/ directories (made by 08_prior.sh), written from what is in them.
Setup of the eleventh climb. Run again after 08_prior.sh; a task that has started is not touched."""
import json, os, sys

H = "/home/dev/local/hill11"
NAME = {"tc": "torch.compile", "vm": "torch.vm"}


def rows(side):
    out = []
    for line in open(f"{H}/llm/{side}/prior/published/run10/llm/log.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "official":
            out.append(r)
    return out


def there(side, task):
    """What is published per task: {task: {file: [runs]}}."""
    P = f"{H}/{task}/{side}/prior/published"
    found = {}
    for run in sorted(os.listdir(P), key=lambda r: int(r[3:])):
        for t in sorted(os.listdir(f"{P}/{run}")):
            for f in sorted(os.listdir(f"{P}/{run}/{t}")):
                found.setdefault(t, {}).setdefault(f, []).append(int(run[3:]))
    lines = []
    for t in ("llm", "generate", "yolov3", "train"):
        if t in found:
            parts = []
            for f in ("config.py", "start_config.py", "journal.md", "log.jsonl"):
                runs = found[t].get(f, [])
                if runs:
                    parts.append(f"`{f}` in " + ", ".join(str(r) for r in runs))
            lines.append(f"  - `{t}`: " + "; ".join(parts))
    return "\n".join(lines)


for task in ("llm", "seq2seq"):
    if os.path.exists(f"{H}/{task}/start_time"):
        sys.exit(f"09_prior_readmes: {task} has started: nothing touched")
for side in ("tc", "vm"):
    r = rows(side)
    listed = "; ".join(f"row {i} {x['sha'][:10]} ({x['qps']:,.0f} / {x['qps_unsynced']:,.0f})" for i, x in enumerate(r))
    best = max(r, key=lambda x: x["qps"])
    if side == "tc":
        now = ("Row 1 is YOUR START STATE NOW: `config.py` and `tree/reusable/` are that state's. The rows 2 to 6 have the change the reading refused.")
        pub = ("`config.py` (your final configuration: row 6's), `start_config.py`, `journal.md`, `log.jsonl` (your rows with their notes), and `reusable/`: THE MODULES OF YOUR FINAL STATE (row 6), "
               "the refused restock of the count words in `small_batch.py` among them. Your tree's `reusable/` is row 1's: a `diff -r` of the two shows what the rows 2 to 6 added.")
        old = ("`README_climbs_4_to_9.md`, `published/run4` to `run9`, `restoration/`: your `prior/` of the tenth climb as it was: what was published of the climbs four to nine, and the record of how your "
               "ninth-climb state was written again on this machine before the tenth (`restoration/SUMMARY.txt` is still the map of the modules of `tree/reusable/` that the tenth climb started from).")
    else:
        now = ("Row 8 is YOUR START TREE NOW (the compiler's source and the engine of that state); your start configuration is its configuration without the one call the reading refused, "
               "`host.huge_code()`, which is the configuration of your rows 1 and 2.")
        pub = ("`config.py` (your final configuration, AS PUBLISHED: with the call of `host.huge_code()` that is not in your `config.py` now), `start_config.py`, `journal.md`, `log.jsonl` (your rows "
               "with their notes), `changes_to_the_compiler.patch` (what your best state changed in your compiler against the tenth's start: all of it is in your tree now), "
               "`last_state_test_vm_gate_by_class.json` (test/test_vm_gate.py on your last state's source, class by class, as it was published).")
        old = ("`README_climbs_4_to_9.md`, `published/run4` to `run9`: your `prior/` of the tenth climb as it was: what was published of the climbs four to nine (its README says which of those "
               "configurations run on a tree of this build and what became of the lost modules in the package's library).")
    text = f"""# Side {side}, task llm: your side's earlier work (written by the setup of the eleventh climb, 6 December 2026)

To READ AND REUSE (RULES.md, "What you may change"). Your start state is already in `config.py` and your tree; what
else you take from here you put in yourself, measured and recorded as a step, and it is held to the checks and to
the rule on refused changes like everything else.

- `tenth/reading.txt`: THE READING OF YOUR BEST STATE of the tenth climb ({best['sha'][:10]}, {best['qps']:,.0f} tokens/s) by an
  independent reader, whole. Your README (beside this directory) quotes what it refused and why. "Row N" in it is
  your N-th official row of the tenth climb, the start row being row 0 (tokens/s with a synchronization after
  every call / without): {listed}.
  {now}
  The directory the reading names as the reader's (`/home/dev/local/cfgloop/r30/...`: its programs and outputs) is
  not yours to open.
- `tenth/checks.txt`: what the checks after the tenth's deadline said of each of your recorded states. They did
  not find what the reading found: a reading looks at what no check exercises.
- `published/run10/llm/`: what your side published of the tenth climb: {pub}
- {old}

Rows of the climbs four to nine are the old machine's and not comparable with rows taken here (RULES.md says by how
much); the tenth climb's rows are this machine's. Paths under `/home/dev/local/hill10` in these files are the tenth
climb's directories, which are not yours to open: what they name of your own work is here or in your tree.
"""
    open(f"{H}/llm/{side}/prior/README.md", "w").write(text)
    library = ("\n  What became of your side's earlier modules ships in your compiler's package (`python -m torch.vm library`, through `run`, is the catalogue): that is your compiler as it ships, and yours to use."
               if side == "vm" else "")
    text = f"""# Side {side}, task seq2seq: what you may read of your side's earlier published work (setup of the eleventh climb, 6 December 2026)

To READ, AS TEXT (RULES.md, "What you may change"): what your side tried on OTHER tasks, what it measured, what
paid and why. Neither side has worked on `seq2seq` in any climb, and nothing of this directory is in your tree.
THIS DIRECTORY IS ALL OF YOUR SIDE'S EARLIER WORK THAT YOU MAY READ.

- `published/runN/TASK/`, for the climbs N = 4 to 10: `config.py` (your side's final configuration of that climb on
  TASK; its docstring describes the pieces it uses), `start_config.py` (what that climb started from), `journal.md`
  (your side's journal: one line per attempt, dead ends too), `log.jsonl` (its rows: `kind` official or quick;
  `note` explains the step; `qps` / `qps_unsynced` the throughput with and without a synchronization after every
  call; `eligible` whether the row counted when it was handed in; `changed` the files of the state).
- What there is, by task and climb:
{there(side, "seq2seq")}
  `generate` was greedy decoding with early exit on a decoder-only model (DistilGPT2): the task nearest to yours.
- WHAT IS NOT HERE, AND NOT YOURS TO FETCH: the modules those configurations import (the `reusable/` package of any
  climb), source patches, recorded states, the readings. The modules of the climbs four to nine were lost with the
  old machine. Those of the tenth climb exist on this machine (in the other task's directories of this experiment,
  `/home/dev/local/hill11/llm/`; in the tenth climb's directories, `/home/dev/local/hill10`; in a published copy)
  and are off limits for this task (RULES.md): what you write for `seq2seq` after reading is your own step, in
  your own tree, measured and recorded like any other.{library}
- Rows of the climbs four to nine are the old machine's (a row bound by the host is 2 to 5% faster here, one bound
  by the device about 1% slower); the tenth climb's are this machine's. Nothing here was run on this task.
"""
    open(f"{H}/seq2seq/{side}/prior/README.md", "w").write(text)
    print(f"{side}: llm/{side}/prior/README.md, seq2seq/{side}/prior/README.md")
