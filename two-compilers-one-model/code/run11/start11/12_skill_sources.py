#!/usr/bin/env python3
"""12_skill_sources.py: the SOURCES of the eleventh climb's skill and profile texts, from the tenth's (read only):
  work_setup/skill_tc/TASK/SKILL.md   the tenth's work_setup/skill_tc/SKILL.md, unchanged (it names no path and no task)
  work_setup/skill_tc/TASK/PROF.md    the tenth's PROF.md with the experiment's path rewritten (not in the two lines that
                                      are excerpts of a log of the tenth's run). For seq2seq also: PART 1 of
                                      prof_step.py, `task()`, is task seq2seq's (SEQ2SEQ_PART below, written from
                                      seq2seq/bench.py), CONFIG is that side's, and a paragraph at the top says which
                                      commands were run where.
  work_setup/skill_vm/TASK/PROF.md    the tenth's llm/vm/PROF.md with the path and the task rewritten; its last sentence
                                      (what a first profile of the start state said) is the TENTH's for llm, said to
                                      be so, unless work_setup/start11/prof_tried_TASK.txt holds what a run on this
                                      climb's start state said (one line; 12_put_texts.sh says how it is made).
work_setup/start11/12_put_texts.sh installs them (tools/putskill.sh, copies, prof_source.txt) and writes the briefs."""
import os, re, sys

H10, H = "/home/dev/local/hill10", "/home/dev/local/hill11"
SEQ2SEQ_PART = '''def task():
    """What the task's bench.py builds, and the callable of the configuration (task seq2seq).
    fn       the callable
    call(i)  the i-th call, as the measurement makes it: one batch of 16 prompts decoded to the end
    reset()  None: the task keeps no state between calls
    BLOCK    4: a call is a whole generation (some 38 decoder steps), so a block is four calls, the first four
             batches of the timed pool (the measurement goes round all sixteen: other prompt lengths, other graphs)
    frames   []: the stock configuration gives torch.compile a function that calls the generator; put
             [(the function you gave to torch.compile, {argument name: value})] here to see its guards
    poke()   the generator's max_new_tokens set to 6: eager follows it at the next call (one of the task's probes)"""
    sys.path.insert(0, "/home/dev/local/hill11/seq2seq")
    import task_common as C

    C.use_torch()
    model, groups, stop, pad = C.load()
    pool = [C.prompts_of(g) for g in groups[:C.POOL]]  # (input_ids, attention_mask) of each batch
    generator = C.generator_for(model, stop, pad)
    fn = load(CONFIG).build(model, pool[0], generator)

    def poke():
        generator.max_new_tokens = 6

    return fn, (lambda i: fn(*pool[i % len(pool)])), None, 4, [], poke
'''


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w") as f:
        f.write(text)
    os.replace(path + ".new", path)
    print(f"{os.path.relpath(path, H)}: {len(text.splitlines())} lines")


skill = open(f"{H10}/work_setup/skill_tc/SKILL.md").read()
assert "hill10" not in skill and "hill9" not in skill
prof = open(f"{H10}/work_setup/skill_tc/PROF.md").read()
lines = prof.split("\n")
excerpts = [i for i, l in enumerate(lines) if "hill10" in l and l.startswith("    .. [")]
assert len(excerpts) == 2, excerpts
prof = "\n".join(l if i in excerpts else l.replace(H10, H) for i, l in enumerate(lines))
assert prof.count("hill10") == 2
for task in ("llm", "seq2seq"):
    write(f"{H}/work_setup/skill_tc/{task}/SKILL.md", skill)
    text = prof
    if task == "seq2seq":
        a, b = "def task():\n", "\n\n# -------------------------------------------------------------------------------------------- PART 2: general"
        i, j = text.index(a), text.index(b)
        assert "StaticCache" in text[i:j]
        text = text[:i] + SEQ2SEQ_PART.rstrip("\n") + text[j:]
        for old, new in (
            ('CONFIG = "/home/dev/local/hill11/llm/tc/config.py"', 'CONFIG = "/home/dev/local/hill11/seq2seq/tc/config.py"'),
            ("PART 1 is the task's (here: llm). PART 2 is general.", "PART 1 is the task's (here: seq2seq). PART 2 is general."),
            ("The one below is task `llm`'s; for another TASK write it from `/home/dev/local/hill11/TASK/bench.py`, and set\n`CONFIG`.",
             "The one below is task `seq2seq`'s, written from `/home/dev/local/hill11/seq2seq/bench.py` (see the note at the top of\nthis page: the excerpts are another task's)."),
            ("TASK stands for your task. Every command below was run on task `llm`, on the state the tenth climb starts from\n",
             "TASK stands for your task, `seq2seq`. THE EXCERPTS ON THIS PAGE ARE NOT YOUR TASK'S: every command below was run\n"
             "on task `llm` (one decode step a call, a state with CUDA graphs and kernels of its own), on the state the tenth\n"
             "climb started from. What is yours here is the method and the two scripts; PART 1 of `prof_step.py` in section 6\n"
             "is written for `seq2seq` (a call is a whole generation, so its numbers are per CALL, not per step, and a block\n"
             "is four calls). SEQ2SEQ_TRIED\n"
             "The commands on task `llm`: on the state the tenth climb started from\n"),
        ):
            assert text.count(old) == 1, old[:60]
            text = text.replace(old, new)
        tried = f"{H}/work_setup/start11/prof_tried_seq2seq_tc.txt"
        text = text.replace("SEQ2SEQ_TRIED", open(tried).read().strip() if os.path.exists(tried) else
                            "That part was NOT RUN before the start: if it fails, correct it from `bench.py`.")
    write(f"{H}/work_setup/skill_tc/{task}/PROF.md", text)

vm = open(f"{H10}/llm/vm/PROF.md").read().replace(H10, H)
a = vm.index("  (tried on your start state before the start, as an untimed job:")
tail_tenth = vm[a:]
assert tail_tenth.count("\n") <= 3
for task in ("llm", "seq2seq"):
    text = vm[:a].replace("(task llm)", f"(task {task})").replace("/run llm vm", f"/run {task} vm").replace("/llm/vm/work/", f"/{task}/vm/work/").replace("survey.py llm vm", f"survey.py {task} vm")
    assert "llm" not in text or task == "llm", [l for l in text.split("\n") if "llm" in l][:3]
    tried = f"{H}/work_setup/start11/prof_tried_{task}_vm.txt"
    if os.path.exists(tried):
        text += "  (" + open(tried).read().strip() + ")\n"
    elif task == "llm":
        text += "  (in the tenth climb, on that climb's start state, as an untimed job: 34 s of GPU time; the report's line 2 began\n  `NEXT: the step is the device's: it waits for the device ...` and named `TORCH_VM_PROF_KERNELS=3` as the move;\n  not tried again on this climb's start state).\n"
    else:
        text += "  (not tried on this task before the start).\n"
    write(f"{H}/work_setup/skill_vm/{task}/PROF.md", text)
