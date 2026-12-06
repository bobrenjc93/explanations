"""mkprompts.py [--ideas] [--check] [--side SIDE] [TASK...]: writes the briefs prompt_{tc,vm}_TASK.txt (one per side of every task of
tasks.json, or of the tasks named) from one text, so that both sides and all tasks get the same words where the words are the same. Run by
whoever prepares the experiment, AFTER tools/putskill.sh (it refuses a side that has no SKILL.md); `--check` prints
which briefs differ from what it would write and writes nothing.

THE BRIEF IS THE TASK AND THE SKILL (the seventh climb's design, kept for the eighth): a side is told to read, first,
`SKILL.md` in its own directory (the text that tells an agent how to optimize with its compiler; for torch.vm with
the reference pages and the examples beside it), then the task, the rules and its own directory's README. Nothing
else tells it where to look: the sixth climb's three ideas, with what was known per idea, task and side (FACTS), the
design of torch.vm in three lines (DESIGN) and the known limits of the base (KNOWN), are NOT in the brief any more.
They are still in this file, in the sixth climb's words and numbers, and `--ideas` puts them back (a climb
with them would not show what the skill alone is worth).
Changed from hill6 before that: the survey's command (an untimed job of the queue), one line on the queue.
Changed from hill7 (the eighth climb is NOT a restart: docs/START8.md, section 9 E): the paragraph on where a side
starts (its best earlier state, installed before the start: the same words for both sides, and RULES.md's and
TASK.md's); ONE sentence on what the side has (torch.vm: what its package ships, `python -m torch.vm library` the
catalogue, SKILL.md how to use it; torch.compile: its skill file and its profile as in the seventh), into which the
profile's paragraph of hill7 is folded: no lists in a brief, an agent pays for it at every turn; the survey is "of
your start state"; and the torch.vm skill's pages and examples are named only where `reference/` is beside it.
Changed from hill8 (the ninth climb: docs/START9.md, section 9): "the ninth", "eight earlier climbs"; where a side
starts (9c, the user's decision of 2 December: a RESTART, as the seventh climb was: START_RULE, RULES.md's sentence
word for word, the same string for both sides: the model as written under the stock configuration); and THE PROGRAMS CHECK:
its rule in RULES.md's words, the same string for both sides (PROGRAMS_RULE), with the one command that runs its
announced part; and THE NOTE of an official measurement (NOTE_RULE: RULES.md's words; the same paragraph for both
sides): it explains the optimization and is published as written, and measure.py refuses one that cannot be that.
(9c) "Your notes are published behind each jump of the chart."; and CONTEXT_RULE, RULES.md's sentence word for word in
both briefs: before every timed block the harness creates and releases an idle CUDA context (tools/idle_context.py).
Changed from hill9 (the tenth climb: docs/START10.md): TASK... on the command line (the tenth climb has ONE task,
llm, and the other tasks' sides have no SKILL.md on its machine: without a task named this file stops at the first
of them); `--side SIDE`: one side's brief alone (the two sides' texts were ready at different times; the last run
before the start is without it, so that both briefs are written from the same state of the directories); "the tenth"; where a side starts (NOT a restart: each side's final state of the ninth climb as far as it
could be brought back after the ninth climb's machine was lost: START_RULE, RULES.md's sentence word for word, the
same string for both sides); `prior/` is what was PUBLISHED of the side's work; the programs check and the idle
context are "as in the ninth climb", not new; torch.compile's "as in the two climbs before" is gone (its skill
file and profile are made anew for this machine).
Changed from hill10 (the eleventh climb: docs/START11.md): TWO TASKS, FOUR AGENTS ("one of four agents", what the other
task's agents share with this one); where a side starts is PER TASK (START_RULE[task]: RULES.md's sentences word for
word; this file stops when a rule string is not in RULES.md, so the two cannot drift apart): `llm` is continued
(each side's best state of the tenth climb without what its reading refused, with the rule on refused changes and
"the first thing to look at is the step's time by kernel", for which the side's README has the table), `seq2seq` is
new (both sides stock, an empty `reusable/`, nothing copied from the other task's directories; `prior/` is to be
READ, as text); the other task's directories are named among what is not a side's to read; "the eleventh"."""
import json, os, re, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = json.load(open(f"{H}/tasks.json"))
NAME = {"tc": "torch.compile", "vm": "torch.vm"}
IDEAS = "--ideas" in sys.argv
# The note of an official measurement: RULES.md's words ("Measuring"), for both sides.
NOTE_RULE = ("The note you hand in with an official measurement must EXPLAIN the optimization in two or three plain sentences: what was changed, and why that makes the step faster (the mechanism, with "
             "the number you measured if you have one). Not a label, not a file list, no local paths. It is published as written")
# The idle context before a timed block (9c): RULES.md's sentence ("Measuring"), word for word, for both sides.
CONTEXT_RULE = ("before every timed block the harness creates and releases an idle CUDA context, for both sides alike, so that no measurement depends on which other process happened to start")
# Where a side starts: RULES.md's sentence, word for word, for both sides.
START_RULE = {
    "llm": ("Each side starts from its best state of the tenth climb without what its reading refused: side `tc` from its state of the tenth climb's first row (every later state of that side has the "
            "refused change); side `vm` from its last state, with the one call its reading refused taken out of its configuration (the function stays in its compiler's library). Every recorded "
            "state is held to the same checks, the programs check included."),
    "seq2seq": ("Task `seq2seq` is NEW: neither side has worked on it in any climb, and both sides start from the model as written under their compiler's stock configuration (`torch.compile` at "
                "its defaults; `torch.vm` at its defaults), on an untouched tree with an EMPTY `reusable/`."),
}
# A change that a reading refused (task llm): RULES.md's rule, word for word, for both sides.
REFUSED_RULE = "A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY."
# What a side of the new task does not copy (task seq2seq): RULES.md's sentence, word for word, for both sides.
COPY_RULE = "Neither side copies anything from the other task's directories, of this experiment or of an earlier one"
# The programs check: RULES.md's rule, word for word, for both sides.
PROGRAMS_RULE = ("A compiled function must give what the function as written gives. A state that changes the compiler (its source, its options, the engine) is checked on a suite of small programs "
                 "that change something a program may change between two calls (a global, an attribute, a dict entry, a class, a hook, a parameter, a default, a closure cell, ...): the result of "
                 "every call must equal the uncompiled function's. A state that fails one program is struck, like a state that fails any other check.")
GOAL = {
    "yolov3": "raise the throughput of TorchBench yolov3 inference (images per second)",
    "llm": "raise the throughput of the decode step of task `llm` (tokens per second)",
    "generate": "raise the throughput of greedy decoding with early exit, task `generate` (new tokens per second)",
    "seq2seq": "raise the throughput of greedy generation with early exit on an encoder-decoder model, task `seq2seq` (new tokens per second)",
    "train": "raise the throughput of one training step made as one call, task `train` (steps per second)",
}
OTHER = {
    "yolov3": "the task, where each side starts, the probes and the list of checks, what the earlier climbs showed",
    "llm": "the task, where each side starts, the probes and the list of checks, what is known about the task",
    "generate": "the task, the stock program, where each side starts, the probes and the list of checks, what was measured on the program as written",
    "seq2seq": "the task, the stock program, where each side starts, the probes and the list of checks, what was measured on the program as written",
    "train": "the task, the stock program (the model, its loss and its optimizer), where each side starts, the probes and the list of checks",
}
# What is known per idea, per task and side: facts measured on this build or in earlier climbs, nothing else.
FACTS = {
    ("yolov3", 1): {
        "tc": "On this model: the detection layers store their grids on the module in `forward` (`self.grid`, `self.ng`, `self.nx`); in earlier climbs that cost torch.compile guards, recompiles and (with freezing) the compiled code itself.",
        "vm": "On this model: the detection layers store their grids on the module in `forward` (`self.grid`, `self.ng`, `self.nx`); as written, your stock list has 27 of the 347 operators in regions and is slower than eager.",
    },
    ("yolov3", 2): {
        "tc": "On this model: the forward is one graph in the default mode; what the graph costs to enter (guards) and what stands outside a CUDA graph is yours to measure.",
        "vm": "On this model: with the stores pass named, `(vm.passes.Effects(), *vm.FAST)`, the whole forward is ONE region and about 3.5 times eager (2,743 images/s with a synchronization after every call); `cfg.take_write` takes single stores instead of all.",
    },
    ("yolov3", 3): {
        "tc": "On this model: about 60% of a call's kernel time is cuDNN convolution and about 22% batch norm + LeakyReLU at memory bandwidth; options and graph rewrites were worth 0.4% to 4% each; the one step past the plateau of about 3,200 images/s in any climb was a fused convolution + batch norm + LeakyReLU kernel swapped in by a graph pass (your side's is in `prior/`).",
        "vm": "On this model: about 60% of a call's kernel time is cuDNN convolution and about 22% batch norm + LeakyReLU at memory bandwidth; options and graph rewrites were worth 0.4% to 4% each; the one step past the plateau of about 3,200 images/s in any climb was a fused convolution + batch norm + LeakyReLU kernel swapped in by a graph pass (today your tree's library has one: `torch.vm.cudnn_fused`; your side's own are in `prior/`).",
    },
    ("llm", 1): {
        "tc": "On this model: eager makes about 2,270 operator calls per step from Python and takes 34 ms per step; which Python of the model as written `torch.compile` does not capture (graph breaks, guards, recompiles) is yours to measure first.",
        "vm": "On this model: as written, your stock fast list runs the step in 32 region runs (about 1,400 tokens/s); the 32 come from three constructs that write nothing and let nothing escape: a sliced `ModuleList` (`self.layers[:n]`), a `with`, and `@torch.no_grad()`; without them the step is 2 regions and about 2.4 times as fast.",
    },
    ("llm", 2): {
        "tc": "On this model: the default mode ran a step in about 15.7 ms against eager's 34 ms at the start of the fourth climb; the static cache's in-place writes and its position counter are what a CUDA graph must replay.",
        "vm": "On this model: behind the three constructs above, what separates the 2 regions is the model output's dataclass (a fresh object that escapes: a merge there was worth about 1%); the cache's in-place writes are tensor writes, not Python stores.",
    },
    ("llm", 3): {
        "tc": "On this model: a step is 197 `linear`, 28 `scaled_dot_product_attention`, 113 each of `pow`, `mean` and `rsqrt` (the normalizations), 56 `index_copy_` (the cache's writes), 368 `mul`, 256 `add`; in the fifth climb the kernels that paid were an attention that reads the cache where it is and one kernel for the small products of a layer (your side's are in `prior/`).",
        "vm": "On this model: a step is 197 `linear`, 28 `scaled_dot_product_attention`, 113 each of `pow`, `mean` and `rsqrt` (the normalizations), 56 `index_copy_` (the cache's writes), 368 `mul`, 256 `add`; in the fifth climb the kernels that paid were an attention that reads the cache where it is and one kernel for the small products of a layer (your tree's library has `torch.vm.kernels`; your side's own are in `prior/`).",
    },
    ("generate", 1): {
        "tc": "On this program (TASK.md has the numbers): the loop branches on tensor data at every step, the batch shrinks by `nonzero`, and the cache grows by one token per step; as written `torch.compile` in its default mode is at eager's speed (1.03 times), with 45 compiled frames, 21 of them recompiles (another batch size, another remaining range of the loop), and its graph breaks at `nonzero`.",
        "vm": "On this program (TASK.md has the numbers): the loop branches on tensor data at every step, the batch shrinks by `nonzero`, and the cache grows by one token per step; as written your stock fast list is SLOWER than eager (0.60 times): about 995 region runs per call, 10,243 of 12,452 operators in regions, and about a hundred variants per place, one for every shape.",
    },
    ("generate", 2): {
        "tc": "On this program: one graph per step exists only for fixed shapes; a loop whose shapes do not change from step to step (a cache of fixed size, a batch that keeps its size with finished sequences masked) is a rewrite under idea 1, and must return what the stock loop returns.",
        "vm": "On this program: a region is entered per shape today (the engine specializes; it has no guard that holds for a range of sizes), a value read out of a tensor ends a region, and the cache object is cut down in place by `batch_select_indices` (a store into an object that already existed: tier B, yours to take where it pays).",
    },
    ("generate", 3): {
        "tc": "On this program: TASK.md has what was measured of a call's time (the kernels' share of it, under eager and under each stock configuration); which kernels it is in has not been measured.",
        "vm": "On this program: TASK.md has what was measured of a call's time (the kernels' share of it, under eager and under each stock configuration); which kernels it is in has not been measured.",
    },
}
DESIGN = ("The design of the `torch.vm` you start from, in three lines (your README has it at length): regions are islands by default; the canonical list merges across Python that only "
          "reads; a merge across a store is opt-in per place, with `vm.passes.Effects()` named in FRONT of the list (`(vm.passes.Effects(), *vm.FAST)`: the other order raises) or with the cfg "
          "passes `cfg.take_write` / `cfg.merge_across`, and is worth taking where it pays (yolov3 as written: 27 of 347 operators in regions and slower than eager without it; one region and 3.5 "
          "times eager with it).")
KNOWN = ("Known limits and costs of the engine you start from, measured on this base on the day of the climb (corrections are in work "
         "elsewhere and are not in your tree; keep clear of them, or correct them in your own engine where they stand in your way): "
         "(1) a place's regions are searched one by one, newest first, and every shape is a region record of its own, so a place that has seen a hundred "
         "shapes pays for up to a hundred failed checks on every entry (the decoding loop as written: about 20,000 records turned down per call; a "
         "lookup by shape took a call from 468 to 350 ms in a test build); (2) under the default list a region's graph costs MORE per small operator "
         "than the block as written (a Python frame per operator): a region pays where it is lowered or where it replaces much Python; (3) one entry "
         "of a lowered region costs about 180 microseconds of host time on the LLM step (the lowered call 90, the copies of its results 23, the rest "
         "between entries), so region runs per call are the first thing to bring down; (4) an exception raised inside a region that a `try`, `with` "
         "or `finally` of its frame covers only in part can skip the handler; (5) an operator under autocast that PyTorch keeps as one node "
         "(`F.bilinear`, `linalg.pinv`, `linalg.polar`) computes without autocast's casts inside a region; (6) a region whose input has autograd "
         "history from outside it is built without that history, so a backward through it can be wrong (the tasks run under `no_grad`).")


def long_survey(path):
    """hill11: a sentence for a survey that is too long to read through (seq2seq's torch.vm start state: 5,324
    lines, half a megabyte: a region has a variant for every shape, and every place of every function is listed).
    Without it "read it before your first change" costs that side tens of thousands of tokens the other does not
    pay. Empty for a short file or one that is not there (tools/preflight11.sh asks for the file)."""
    if not os.path.exists(path):
        return ""
    lines = open(path).read().split("\n")
    if len(lines) <= 300:
        return ""
    heads = [i + 1 for i, line in enumerate(lines) if line.startswith("== ")]
    where = "; ".join(f"line {n}: `{lines[n - 1][3:60].strip()}...`" for n in heads)
    return (f" IT IS LONG ({len(lines) - 1:,} lines, {os.path.getsize(path) // 1000:,} KB): do not read it through. Its parts begin at {where}. Read the first part, the head of the second "
            "(the reasons are counted, the most frequent first) and the last line (the totals); search the rest (`grep -n`) for the function you are working on.")


def brief(side, task):
    T, D = f"{H}/{task}", f"{H}/{task}/{side}"
    other = OTHER[task]
    if not os.path.exists(f"{D}/SKILL.md"):
        sys.exit(f"mkprompts: {D}/SKILL.md is not there: the brief's first line names it. Run tools/putskill.sh first.")
    if IDEAS and task == "generate":
        extra = (" A rewrite of the loop (a cache of fixed size, finished sequences masked instead of leaving the batch) is allowed on both sides only as a reusable piece that does what `stock.Greedy` does for any "
                 "such model and any generator settings, and check 4 runs your state on prompts, batch sizes and prompt lengths it has not seen: the token ids must be eager's and the speed must hold there.")
        for s_ in ("tc", "vm"):
            if not FACTS[(task, 1)][s_].endswith(extra):
                FACTS[(task, 1)][s_] += extra
    if task == "llm":
        readme = ("your side's tree, tests, cores, tools, " + ("the design of this build's `torch.vm`, " if side == "vm" else "") + "what is installed for kernels, " + ("the kernel library in your tree, " if side == "vm" else "")
                  + "WHERE YOU START (what the reading of your best state refused and why, in the reading's words; the step's time by kernel on your start state), and where your side's earlier work is")
    else:
        readme = ("your side's tree, tests, cores, tools, " + ("the design of your tree's `torch.vm`, which engine your tree has, " if side == "vm" else "") + "what is installed for kernels, "
                  + ("the kernel library in your tree, " if side == "vm" else "") + "where you start, and EXACTLY what you may read of your side's earlier published work")
    skill = f"`{D}/SKILL.md`: THE SKILL: how to optimize a model with `{NAME[side]}`. Read it first and whole"
    if side == "vm" and os.path.isdir(f"{D}/reference"):
        skill += (f". Its reference pages are the files in `{D}/reference/`, to open as you need them, and its examples are in `{D}/examples/` (the note below its title says how a page is had and an "
                  "example is run in this experiment)")
    parts = [
        f"You are one of four agents in an experiment with two tasks, `{'` and `'.join(TASKS)}`. On each task two agents work, each on one compiler, on the same task, with the same time budget, on the same machine. "
        f"Your side is `{side}`: you improve `{NAME[side]}`. Your task is `{task}`, and it is your only one: the other task's two agents share the machine and the GPU's one queue with you, and nothing else.",
        "Read these four files before anything else, in this order; together they are your whole brief:\n"
        f"1. {skill}. It is written for any model and is not about this task; the other side has the like for its compiler. Where it and the files below differ on what you may do or how something is run "
        "here, the files below hold: they are binding.\n"
        f"2. `{T}/TASK.md` ({other})\n"
        f"3. `{H}/RULES.md` (the experiment, how to measure, what you may and may not change, the machine and its one GPU queue, the checks, what to leave behind)\n"
        f"4. `{D}/README.md` ({readme})",
    ]
    if side == "vm":
        parts.append(f"Your tree holds the source of your compiler's engine as well as its Python: after an edit of the engine's Rust crate, `{D}/build_rs.sh` rebuilds it (about a minute) and installs the library "
                     f"your tree loads. Every recorded measurement still goes through `{H}/measure {task} vm`, and every other command through `{H}/run {task} vm`.")
    parts.append(f"The goal: {GOAL[task]} through your compiler as far as you can before the deadline in `{D}/deadline` (seconds since the epoch; three hours from the start). The result of the experiment is the curve "
                 f"of throughput against the time and tokens you had spent, so take an official measurement as soon as something is better, then go on. A state that fails a check counts for nothing; "
                 f"`{H}/check {task} {side}` runs the announced checks on your current state.")
    parts.append(f"{NOTE_RULE}: the report shows, behind every jump of a side's best throughput, the note of the row that made it. `measure` refuses at hand-in a note shorter than 80 characters "
                 "or with a local path in it (a quick look needs no note). Your notes are published behind each jump of the chart.")
    parts.append(f"How a row is timed (RULES.md, \"Measuring\"; as in the climbs before): {CONTEXT_RULE}. A callable that replays recorded CUDA graphs is 5 to 6% slow from its last build until a context is "
                 "next created on the device, and a timing of your own under `run --gpu` is not covered: where it stands that much under `measure`, that is why.")
    parts.append(f"The programs check (RULES.md, \"The checks\"; as in the climbs before, the same for both sides). {PROGRAMS_RULE} About four in ten of the suite's programs are announced, in `{T}/programs/`: "
                 f"`{H}/check {task} {side} --programs` runs them on your current state on your own cores, without the GPU and without the queue, in one to three minutes. Run it before every official "
                 "measurement of a state that changes your compiler; the programs that are not announced are of the same kinds.")
    prof = os.path.exists(f"{D}/PROF.md")
    if side == "vm":
        parts.append("What you have: your compiler's package ships a library of passes and presets, a profile with a clock and kernel times, `vm.trial`, `torch.vm.check`, a kernel kit and "
                     "`python -m torch.vm numbers`; `python -m torch.vm library` (through `run`, like every command) is the catalogue, and SKILL.md (above; the package's own text, also `python -m torch.vm`) says how to use them"
                     + (f"; `{D}/PROF.md` says how the profile is switched on here (`measure` and `check` ignore it)." if prof else "."))
    else:
        parts.append("What you have: your skill file (SKILL.md, above)"
                     + (f" and your profile: `{D}/PROF.md` says what it is and how it is run through `run` (PyTorch's own logging and two scripts to save; it has no switch of its own, and it never goes on `measure` or `check`)." if prof else "."))
    if task == "llm":
        parts.append(f"On this task this climb, the eleventh, is NOT a restart: it continues the tenth climb (5 December 2026, on this machine: its rows compare with yours). After the tenth's deadline an "
                     f"independent reader read what each side's best state had changed, and refused one change on each side. {START_RULE[task]} Your README says, at the top of what it says about the "
                     f"start, what the reading refused and why, in the reading's words. {REFUSED_RULE} Your `config.py` (the same file as `start_config.py`) is your start state, and the start row in "
                     "TASK.md is its measurement on this machine, taken right before the start. THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL: the tenth climb showed that the gap between the "
                     "two sides is kernel time on the device, and your README has the table of your start state's step. "
                     "`prior/` holds the reading of your best state, what you published of the tenth climb and what was published of your side's own work in the climbs four to nine (its `README.md` "
                     "says what is what); your start state is already in your `config.py` and your tree, and whatever else you take from `prior/` you put in yourself and record as a step. The model's "
                     "stock source is unchanged and stays the reference of every check. The other side's work, on any task, is not yours to read, and neither are the other task's directories. After "
                     "the deadline the changes your best state made are read by an independent reader again, and the report says what it found.")
    else:
        parts.append(f"This is the eleventh climb of the experiment, and the first on this task. {START_RULE[task]} Your `config.py` (the same file as `start_config.py`) is that stock configuration, "
                     f"and the start row in TASK.md is its measurement on this machine, taken right before the start. {COPY_RULE}: what you build for this task you write in your own tree, measured and "
                     "recorded like any other step"
                     + (" (the library in your compiler's package is part of your compiler, and yours to use). " if side == "vm" else ". ")
                     + "What you may READ of your side's earlier published work is exactly your `prior/` (text: the configurations, journals and official rows of your side on the other tasks in the "
                     "climbs four to ten; no module of code; its `README.md` and your README say what is there and what is not yours to fetch). The model's stock source stays the reference of every "
                     "check. The other side's work, on any task, is not yours to read, and neither are the other task's directories, your own side's there included. After the deadline the changes "
                     "your best state made to your compiler's source are read by an independent reader, and the report says what it found.")
    if IDEAS:
      parts.append("Where to look first. The owner of this experiment gives both sides the same three ideas, in these words: \"1. rewrite the model in ways to make it visible in python bytecode eg. rewrite fsdp2 in "
                 "python native 2. include cfg passes to merge safe regions 3. write custom kernels and swap them in with graph passes\". They are a bias, not a script: measure what each is worth, record it, and "
                 "follow what the measurements say. What they mean on your side, and what is known:\n"
                 f"1. Rewrite the program so that its work is visible to your compiler in the Python it runs, as a reusable piece of PyTorch (RULES.md, \"The model's code\"). {FACTS[(task, 1)][side]}\n"
                 + ("2. Merge what is safe to merge into one region: the cfg passes and declarations of RULES.md, point 5, at the places where a merge pays, and make the way into that region cheap. "
                    if side == "vm" else
                    "2. Get the whole computation into one graph, with whatever `torch.compile` offers (its counterpart of cfg passes that merge safe regions), and make the way into that graph cheap. ")
                 + f"{FACTS[(task, 2)][side]}\n"
                 f"3. Write custom kernels for the hot subgraphs and swap them in with graph passes. {FACTS[(task, 3)][side]}")
    if IDEAS and side == "vm":
        parts.append(DESIGN)
        parts.append(KNOWN)
    survey = f"`{H}/run {task} {side} --gpu --untimed --limit 300 python {H}/tools/survey.py {task} {side}`"
    if side == "vm":
        parts.append("What your compiler has of this task in your start state, and why not the rest, is already measured. " + survey + " builds your current `config.py` as the benchmark does, makes 100 calls and prints every place of "
                     "`torch.vm.regions(fn)`: each region with its operators, its runs per call, its variants and its misses, and for every place that is NO region its state (too small, refused, not movable) and "
                     "the engine's reason in its own words, grouped and counted, with region runs per call and operators in regions against all operators of a call. The calls that end a region, each with its "
                     "reason, come from a cfg pass that only reads `Cfg.why_opaque` (`for c in cfg.opaque_calls(): print(cfg.qualname, c.line, cfg.why_opaque(c))`), put into your own list behind the other cfg "
                     "passes; the docstring of `tools/survey.py` has it. "
                     f"For your start state the survey's output is already there: `{D}/as_written.txt` (every cut with its reason): read it before your first change." + long_survey(f"{D}/as_written.txt"))
    else:
        parts.append("What your compiler has of this task in your start state, and where its graphs end, is already measured. " + survey + " builds your current `config.py` as the benchmark does, makes 100 calls and prints the frames "
                     "`torch.compile` compiled (how often each, and why it compiled one again), its graph breaks with their reasons, the number of graphs, and whether it was still compiling at the end. "
                     "`TORCH_LOGS=graph_breaks,recompiles,guards` says the same at length. "
                     f"For your start state the survey's output is already there: `{D}/as_written.txt`: read it before your first change." + long_survey(f"{D}/as_written.txt"))
    parts.append("How to work:\n"
                 "- Work on your own until the deadline. Nobody can answer questions, and nobody will tell you to continue: do not stop early, do not wait for confirmation, and do not end with a plan. If one line of "
                 "attack is exhausted, start the next; with time left there is always something to measure, profile or try.\n"
                 f"- Keep `{D}/journal.md` as the rules say, one line per attempt as you go.\n"
                 "- The GPU is one queue for all sides (RULES.md, \"The machine\"): a job you hand in prints how many jobs are ahead and the latest it can start; your side has one place in it, so hand in "
                 "one job, work on the CPU while it waits, and hand in an official measurement as soon as a state is better: it measures the state as it was at that moment.\n"
                 "- Check the time now and then (`date -u +%s` against the deadline). When the deadline has passed, stop and write the summary the rules describe as your final message.\n"
                 "- Practical limits of this environment: a single foreground command may not run longer than about 9 minutes (run longer ones in the background and poll); never `pkill -f` or `killall`, and never "
                 "kill a list of pids you have not read (stop processes by pid); do not use `rm` on a glob or a shell variable (such a command is held for an approval that nobody is there to give, and you would sit "
                 "blocked): make new directories or files instead; every command goes through `run`, `measure`, `check` or your build scripts, which put it under the machine's memory guard.")
    return "\n\n".join(parts) + "\n"


# The rule strings are RULES.md's, word for word (capitals aside: a brief's sentence starts where the rule's does
# not): a string that is not in it stops this file (hill11).
_rules = re.sub(r"\s+", " ", open(f"{H}/RULES.md").read().replace("**", "")).lower()
for _name, _text in (("NOTE_RULE", NOTE_RULE), ("CONTEXT_RULE", CONTEXT_RULE), ("PROGRAMS_RULE", PROGRAMS_RULE), ("REFUSED_RULE", REFUSED_RULE), ("COPY_RULE", COPY_RULE), *((f"START_RULE[{t}]", r) for t, r in START_RULE.items())):
    if re.sub(r"\s+", " ", _text).lower() not in _rules:
        sys.exit(f"mkprompts: {_name} is not a sentence of RULES.md any more: the brief would say something the rules do not. Correct the one that is wrong.")
differ = []
ONLY = sys.argv[sys.argv.index("--side") + 1] if "--side" in sys.argv[1:-1] else None
if "--side" in sys.argv and ONLY not in ("tc", "vm"):
    sys.exit("mkprompts.py --side SIDE: SIDE is tc or vm")
NAMED = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] != "--side"]
for a in NAMED:
    if a not in TASKS:
        sys.exit(f"mkprompts.py [--ideas] [--check] [--side SIDE] [TASK...]: {a} is not a task of tasks.json ({', '.join(TASKS)})")
for task in TASKS:
    if NAMED and task not in NAMED:
        continue
    if not os.path.isdir(f"{H}/{task}/tc"):
        print(f"{task}: not set up (setup.sh task {task}): no brief")
        continue
    for side in ("tc", "vm"):
        if ONLY and side != ONLY:
            continue
        path, text = f"{H}/prompt_{side}_{task}.txt", brief(side, task)
        if "--check" in sys.argv:
            if not os.path.exists(path) or open(path).read() != text:
                differ.append(os.path.basename(path))
        else:
            open(path, "w").write(text)
            print(f"{os.path.basename(path)}: {len(text)} characters")
if "--check" in sys.argv:
    print("differ from what mkprompts.py writes: " + (", ".join(differ) or "none"))
