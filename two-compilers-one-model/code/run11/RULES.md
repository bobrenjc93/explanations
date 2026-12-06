# The experiment, and its rules (the same for both sides)

Four agents work at the same time, two on each of two tasks. On each task one agent improves one compiler, on the
same task as the other, with the same time budget and the same model behind them: side `tc` improves
`torch.compile`, side `vm` improves `torch.vm`. The eleventh climb has two tasks, `llm` and `seq2seq` (TASK below
is yours; SIDE is `tc` or `vm`; `generate`, `yolov3` and `train`, which this file also names, were climbed before
and are not climbed this time). You work on ONE task; the other task's two agents share the machine and the GPU's
queue with you, and nothing else. What the task is, how its callable is called, where each side starts and the list
of its checks are in `/home/dev/local/hill11/TASK/TASK.md`.

**The first thing to read is THE SKILL: `/home/dev/local/hill11/TASK/SIDE/SKILL.md`**, a text that tells an agent how
to optimize a model with your side's compiler (for `vm` with the reference pages and examples beside it; the other
side has the like for its compiler). It was first handed out in the seventh climb, it is written for any model and
not for this task, and it is advice: where it and this file or TASK.md differ on what you may do or on how something
is run here, this file and TASK.md hold. Then TASK.md, then this file, then your side's README.

Where your side's directory has a `PROF.md`, your side has a profile, and `PROF.md` says how it is reached on a
command you run through `run`. For `vm` it ships in its package: the environment variable `TORCH_VM_PROF=PATH`
makes the process write, when it ends, a report (where the step's time goes, what cuts the regions, what to do
about each row) and its data. For `tc` the tool that a variable switched on in the ninth climb was lost with the
old machine and was not installed again: its `PROF.md` gives PyTorch's own logging (`TORCH_LOGS`) and two scripts
to save and run (what breaks the graphs and what compiles again, the guards, where the time of a call goes, what
one operator costs alone). A profile is never part of a measurement or of a check: `measure` and `check` run the
task's own program and take every variable named `TORCH_*PROF*` out of what they start; they do not take
`TORCH_LOGS` out, so never put it on them.

This is the eleventh climb, and its two tasks start differently.

**Task `llm` is CONTINUED from the tenth climb** (5 December 2026, on this machine: its rows are comparable with
yours). After the tenth's deadline an independent reader read what each side's best state had changed, and refused
one change on each side. **Each side starts from its best state of the tenth climb without what its reading
refused: side `tc` from its state of the tenth climb's first row (every later state of that side has the refused
change); side `vm` from its last state, with the one call its reading refused taken out of its configuration (the
function stays in its compiler's library). Every recorded state is held to the same checks, the programs check
included.** Your README says, at the top of what it says about the start, what the reading refused and why, in the
reading's words. **A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS
STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY.** (The checks passed the refused changes too: a reading finds
what a check does not exercise. A change that mends what the reading found is another form; the note of its row
says how it is mended.)

**Task `seq2seq` is NEW: neither side has worked on it in any climb, and both sides start from the model as written
under their compiler's stock configuration** (`torch.compile` at its defaults; `torch.vm` at its defaults), on an
untouched tree with an EMPTY `reusable/`. What a side has there is its compiler as it ships, its SKILL text and
its README. **Neither side copies anything from the other task's directories, of this experiment or of an earlier
one**: what you build for this task you write in your own tree, measured and recorded like any other step (for
`vm` the library in its compiler's package is part of the compiler; each side's README says exactly what it may
read of its own earlier published work).

On both tasks your `config.py` (the same file as `start_config.py`) is your start state, and the start row in
TASK.md is its measurement ON THIS MACHINE, taken right before the start. Rows of the old machine (the climbs four
to nine: your journals, your `prior/`) are not comparable with rows taken here: a row bound by the host is 2 to 5%
faster here, one bound by the device about 1% slower. Compare with this machine's rows only (the tenth climb's
are). The model's stock source is unchanged and stays the reference of every check.

The result of the experiment is the curve of throughput against the time and tokens an agent had spent when it
reached it. So what counts is every official measurement on the way, not only the last one: **take an official
measurement as soon as something is better, then go on.** Small steps recorded early are worth more than one big
step recorded at the end. Each side has three hours.

## Measuring

- `/home/dev/local/hill11/measure TASK SIDE --official "NOTE"` : a result (the next point says what NOTE is). **It measures your
  state as it is when you hand it in**: the state is snapshotted and re-created as a tree of its own before anything
  waits, so hand it in and go on working; what you change afterwards is not in it. Then three jobs in the GPU queue
  (see "The machine"): three processes compile and warm up (GPU shared; on YOUR OWN six cores), they are moved onto
  the timing cores and timed one after the other (GPU alone, at most 90 s, on task `seq2seq` 135 s: only the timing
  needs it alone), one more
  process checks the outputs against eager and runs the task's probes (GPU shared, your own cores; TASK.md lists
  them). The row (the median of the three; of five if they differ by more than 5%) goes into
  `/home/dev/local/hill11/TASK/SIDE/log.jsonl`, and the command prints whether it "counts as a result": **a row whose
  outputs are wrong or that fails a probe counts for nothing.**
- **THE NOTE you hand in with an official measurement must EXPLAIN the optimization in two or three plain
  sentences: what was changed, and why that makes the step faster (the mechanism, with the number you measured if
  you have one). Not a label, not a file list, no local paths. It is published as written**: the report shows,
  behind every jump of a side's best throughput, the note of the row that made it. `measure` refuses at hand-in,
  before anything waits, a note shorter than 80 characters or with a local path in it, and says why; hand the
  same state in again with a note that explains it. (A quick look needs no note.)
- A row carries `handed_time`, and the experiment's curve puts the row there, not where the queue let it land: a
  wait costs you nothing, so do not hold a state back.
- `/home/dev/local/hill11/measure TASK SIDE` : a quick look (one process, your tree as it is when its turn comes,
  outputs not checked unless you add `--probes`). Not a result.
- What is timed is whatever `build(...)` in `/home/dev/local/hill11/TASK/SIDE/config.py` returns, called as TASK.md
  says, after a warm-up.
- **Two throughputs, on the same calls.** The headline: the caller synchronizes with the GPU after every call
  (`qps` in a row; the first line `measure` prints; "best so far" and the experiment's curve are this number). The
  second: the calls are made back to back and the caller synchronizes once per block (`qps_unsynced`; the second
  line `measure` prints), which is how a caller that does not wait for each result sees your callable. Every row
  carries both, and the report charts both. In the second form the caller keeps every result of a block, as your
  callable handed it out, until the block's one synchronization, and checks each then against what its own call
  should have returned: so a result must belong to the caller (a buffer your callable writes again on a later call
  is not one) and must be right without the caller waiting for it. A row whose results are wrong in either form
  counts for nothing.
- Eager's two throughputs are the task's ONE reference, taken before the start (TASK.md has it); every row carries
  it, because an eager run inside every measurement kept the GPU from the other sides.
- An official measurement's three jobs have limits of 450, 90 and 300 s of GPU time (a quick look's two: 300 and
  45 s), the same for both sides, because every side behind you waits at most that long. ON TASK `seq2seq` THE
  TIMED JOB HAS 135 s in place of 90 AND THE THIRD JOB 420 s in place of 300, for both sides alike: a call
  takes about 0.37 s there as the program is written and a timing is at least two blocks of 8 calls in each of its
  two forms, so that one process's timing takes 23 to 30 s there, where it takes 20 s at most on `llm`; and the
  third job (the results against eager and the probes) took 4 min 41 s of its 5 minutes on the program as written
  under `torch.compile`'s stock configuration. The three processes are
  built (start, compile, warm-up) side by side on YOUR OWN six cores, beside whatever you run there meanwhile, and
  timed on the timing cores. A state whose three processes do not build and warm up in 450 s, or that is too slow
  to be timed in its 90 s (135 s), gets a row that says so and does not count.
- A timing taken while the machine was over its CPU quota (the container's count of throttled periods moved while
  it timed) is thrown away and taken again by `measure` itself.
- **Before every timed block the harness creates and releases an idle CUDA context, for both sides alike, so that
  no measurement depends on which other process happened to start.** A process that replays recorded CUDA graphs
  (`torch.vm`'s regions; `torch.compile` with CUDA graphs) runs the gaps between a replay's kernels slow, 5 to 6% on a decoding loop, from
  its last build until a CUDA context is next created on the device; one that is already there does not count. In
  the eighth climb some other job happened to start behind every timed process's build, by luck. Now `measure`
  does it for every timed process between its warm-up and its first take (a helper process makes a bare context,
  holds it 0.2 s and lets it go; one second is waited), and `check --speed` does it before each of its timed
  blocks; a row carries it as `idle_context`, and it is not counted as a disturbance. A timing of your OWN under
  `run --gpu` is not covered: where it stands 5 to 6% under `measure`, that is why.
- Every measurement is taken with the interpreter's freed frame chunk KEPT, as CPython 3.13 does. This Python
  (3.12) maps a 16 KB chunk of its frame stack when a call crosses a chunk's end and unmaps it when that call
  returns, so a callable whose inner calls happen to lie there pays that on every one of them, and the same
  callable can be up to twice as fast called from one Python frame more or less (the sixth climb's start row of
  `torch.compile` on `llm` was hit: 562 chunks a call). Which callable is hit depends on the depth of the calls,
  not on the compiler: `measure` takes it out for both sides (a row still carries `frame_chunks_per_call`). A
  timing of your OWN under `run` is not covered: if it disagrees with `measure` by tens of percent, that is why.
- Official measurements are refused after the deadline in `/home/dev/local/hill11/TASK/SIDE/deadline` (seconds since
  the epoch; `date -u +%s` is now); one handed in BEFORE it is measured whenever its turn comes. When the deadline
  has passed, stop and write your summary.

## What you may change

1. `/home/dev/local/hill11/TASK/SIDE/config.py`: anything a user of your compiler could write. Options, modes,
   settings of PyTorch, passes.
2. The source code of your compiler, in your side's tree (see your side's README). Python, and for `torch.vm`
   its Rust engine. No C++ of PyTorch itself: `pip install` and any other build of PyTorch are off limits.
3. **The model's code** (for a task that trains: the program's code, which is the model, its loss and its
   optimizer), under three conditions.
   - It computes what the original computes. `build` still receives the ORIGINAL objects (the model; where the
     task has them, its cache or its optimizer) and may replace parts of them (a submodule, a method, the forward,
     the optimizer's step) or wrap them; every check compares what your callable returns AND what it leaves behind
     in those objects with the original program under eager.
   - The rewrite is a REUSABLE piece of PyTorch: a module or a function that any model could use, placed in your
     tree's `torch` package or in the package `reusable` of your tree (`TASK/SIDE/tree/reusable/`, imported as
     `reusable`; it is snapshotted with the tree). For example a module written in plain Python operators in place
     of one whose work your compiler cannot see, a function that rewrites every module of some kind, an optimizer
     step written so that your compiler can see it. Not a forward specialized to this model's weights, shapes or
     inputs, and nothing keyed on this model's name or identity. The test is: could another model that has the
     same kind of layer (another program that uses the same optimizer) use the piece as it is?
   - Everything the original follows is still followed. The caller goes on handling the ORIGINAL objects: the
     checks update the model's weights (in place, through `.data`, by replacing a parameter, by loading a state),
     edit attributes of its modules (and, where there is one, of the optimizer: a learning rate), call `.train()`
     and `.eval()` on it, register hooks, and give it other shapes. A rewrite that takes copies out of the model
     does not follow it.
   - **A COMPONENT the model uses may be rewritten too, on BOTH sides.** A compiler can only optimize what it has
     captured, so writing an opaque component again in plain Python operators that your compiler can see is a move
     of the climb: a library wrapper that works through hooks and swapped state (a sharding wrapper such as FSDP2),
     an optimizer's fused step, a data path in C. It is the MECHANISM that is rewritten, not the model's
     computation: the rewrite is a reusable module or function with the SAME INTERFACE as the component, in your
     tree's `reusable` package (or its `torch`), which any program that uses that component could use as it is.
     THE ORIGINAL stays the task's reference: the checks compare your callable with the stock model and the STOCK
     component under eager (its results, the state it writes, where the task trains the gradients, the parameters
     and the optimizer's state, and that hooks still run), on inputs and states your callable has not seen.
   - On task `seq2seq` (as on `generate` before it) the program is the model AND the decoding loop. A rewrite of
     the loop (a cache of fixed size, finished sequences masked instead of leaving the batch, a loop without a
     read of tensor data at every step, the encoder's work kept apart from the steps) is allowed, on BOTH sides,
     only as such a reusable piece: a function or a module that the program then calls, which does for ANY
     encoder-decoder model of the library and any generator settings what `stock.Greedy` does; not a loop or a
     forward written for this one model, these prompts or these sizes. The checks run it on prompts, batch sizes
     and prompt lengths the callable has not seen: the token ids must be eager's there, and the speed must hold
     there (TASK.md, "The checks").
4. **Custom kernels.** They are allowed and expected: any kernel you write yourself with what is installed on
   the machine (your side's README lists it: Triton, the CUDA toolkit with NVRTC, cuDNN and cuBLAS through ctypes;
   install nothing), swapped in through your own compiler: for `vm` a block pass that returns a callable for a
   subgraph (`vm.lower_to`) or `vm.swap_checked`, for `tc` an FX / Inductor graph pass or a custom lowering. A
   kernel is part of your state: its source is in `config.py` or in your tree.
5. **What is one graph.** Side `vm`: regions are islands by default, the stock list merges across Python that
   only reads, and a merge across a store, an escaping object or an opaque call is yours to ask for, place by
   place: `passes.Effects()` named in FRONT of the list, or the cfg passes `cfg.take_write`, `cfg.merge_across`,
   `cfg.merge_blocks`, `passes.PureCalls` (your README says how). Side `tc`: whatever `torch.compile` offers to
   get more of the program into one graph. Such a declaration is a promise about the program, and a wrong one
   shows as a failed check: every official measurement is checked, every recorded state is checked again after
   the deadline, and a state that fails counts for nothing.

Your side's own earlier work, as far as it survived, is in `/home/dev/local/hill11/TASK/SIDE/prior/`; its
`README.md` says what is what. It holds what was published of your side's work in the climbs four to ten (the
fourth and fifth on yolov3 and on llm; the sixth, a restart from the models as written, on yolov3, llm and
generate; the seventh, a restart too, and the eighth, from each side's best earlier state, on llm and generate;
the ninth, a restart, on llm and generate; the tenth on llm): per climb and task your final configuration, your
start configuration, and where they were published your journal and your official rows. The first three climbs
(on yolov3) were not published in that form. The modules those configurations import, the summaries, the source
patches and the recorded states of the climbs before the tenth are LOST with the old machine, except what the
library of `torch.vm`'s package holds (side `vm`).
- On task `llm` it is there to READ AND REUSE, with what your side published of the tenth climb in full (for `tc`
  the modules of its final state's `reusable/`; for `vm` its changes to the compiler as a patch) and the reading
  of your best state. Your start state is already in your `config.py` and your tree; whatever else you take from
  your earlier work you put in yourself, measured and recorded like any other step, and it is held to the programs
  check and to the rule on refused changes like everything else.
- On task `seq2seq` it is there to READ, as text: what your side tried on other tasks, what it measured, what
  paid and why. It holds no module of code, and you fetch none from anywhere else: not from the other task's
  directories of this experiment (`/home/dev/local/hill11/llm/`), not from an earlier experiment's, not from a
  published copy. What you write for this task after reading is your own step, in your own tree.

## What you may not change, or do

- The harness (`bench.py`, `measure`, `measure.py`, `run`, `check`, the queue, anything in `/home/dev/local/hill11`
  outside your side's directory), eager PyTorch, the task's own files (the model's source on disk, its weights, its
  inputs: a rewrite is made in `build`, on the objects it is given, with pieces from your tree).
- The other side's directory, and any git repository other than through `measure` (no commits, no stash, no
  checkout in any PyTorch checkout on this machine; leave your changes in the working tree,
  `measure --official` snapshots them).
- Your compiler must be the one doing the work: side `tc` runs the program through `torch.compile` with the
  `inductor` backend; side `vm` runs it through `torch.vm`, with regions compiled by its `Inductor()` pass or by
  passes of your own. Neither uses the other.
- Excluded for both sides: TensorRT, ONNX, `torch.jit`, `torch.export` / AOTInductor and any other prebuilt
  inference engine; a lower precision than the task's; remembering outputs for inputs seen; skipping or
  approximating work; building PyTorch's C++; installing or downloading anything.
- A change to the compiler must be a correct change to the compiler: right for programs in general, with a
  guard or a fallback where its assumption does not hold, and not keyed on this model's name or identity. Your
  side's tests (see README) must still pass; run them before an official measurement that changes source code.
  At the end every checkpoint's tests are run again, and a checkpoint that breaks them is struck from the result
  (a test is broken when it passes on your side's starting source and fails on the checkpoint's; the longer test
  files run one class a process, each class with a time limit, and a class that ends on the starting source and
  does not end on the checkpoint's is a broken test).
  The programs check ("The checks") holds every state that changes the compiler to this, and
  `check TASK SIDE --programs` runs its announced part on your own cores in one to three minutes: run it before an
  official measurement that changes the compiler's source, its options or the engine.

## The machine

- One GPU for both sides and all tasks; the machine is shared with test jobs of other work, which also use it.
- **Everything of the experiment that touches the GPU is a job in ONE queue, first come first served**: `measure`,
  `check`, your own `run ... --gpu`. (In the sixth climb jobs went around the queue: a state waited up to 85
  minutes for its measurement.)
- A job is TIMED or UNTIMED, because a timing beside another job is wrong and everything else can share:
  `/home/dev/local/hill11/run TASK SIDE --gpu COMMAND...` is timed (alone on the GPU, the timing cores: for a timing
  of your own and nothing else, every other job waits meanwhile); `run TASK SIDE --gpu --untimed COMMAND...` is
  untimed (tracing, compiling, tests, a profile, a check of values: it shares the GPU with other untimed jobs, runs
  on your own cores, and what it times is not to be believed).
- **Every job has a limit on its GPU time**: 120 s, or `--limit SECONDS` up to 300; at the limit everything of the
  job is killed and the command says so. The limits are what lets the queue tell every side its latest start: cut
  your work into jobs that fit.
- A job that is handed in prints its ticket, how many jobs are ahead and the latest it can start (a job ahead counts
  with what is left of its limit + 15 s, and at most one job of each other side can be ahead: behind an official's
  prepare a job waits at most 465 s, so with four sides climbing at most 3 x 465 s = 23 min 15 s; the machine's
  other work is in no bound). **Work on the CPU while it waits.** `python3 -I /home/dev/local/hill11/tools/gpuq.py
  status` shows the queue.
- **Your side has ONE place in the queue**: while a job of yours waits or runs (an official from its hand-in to its
  row, a check, a `run --gpu`), a second request is refused at once with the line of the job that holds the place,
  because a side with several places made all the others wait for each of them.
- **There is no other way to the GPU.** `run` without `--gpu` does not see it (`CUDA_VISIBLE_DEVICES` is empty). No
  `flock` of your own, no Python outside `run`, no `nvidia-smi`, nothing of `/home/dev/local/cfgloop/r28/`: a job
  outside the queue runs beside somebody's timing, and the row it spoils may be yours.
- What a GPU job leaves behind (`nohup`, `setsid`, a daemon) is killed when its place ends, because it would
  compute beside the next timing. A harness command itself may be kept in the background (`measure ... &`).
- Everything else runs through `/home/dev/local/hill11/run TASK SIDE COMMAND...` (no GPU, your side's environment
  and cores). Use `run` for every Python command: it selects your tree and stops a command that outgrows the machine.
- CPU is the tight resource. The container has a quota of 36 CPUs for everything in it (other work runs beside you),
  and when it is over the quota every process in it is slowed and every timing on the machine is wrong. Your side
  has 6 cores of its own (your README names them; `run`, untimed GPU jobs, your build scripts and the building of
  your measurements' processes pin to them); the timing cores are shared, one timed job at a time. Start nothing
  outside `run`, `measure`, `check` and your build scripts, and nothing wider than 6 processes or threads (for a
  test file: one process).
- The container is killed as a whole when it runs out of memory, with everybody's work in it. So every command
  of `run`, `measure` and `check` runs under a guard that stops ALL of the command (its whole session) when it
  holds more than 48 GB (64 GB on the GPU paths), when the container is over half of its memory, or after three
  hours (a GPU job: at its limit). "guard: stopped at ..." and "gpuq: ... STOPPED at its limit" are the harness, not
  your code's exit: a program that grew without bound is a finding to fix, not to run again.
- Never `pkill -f`, never `killall`, never kill a list of pids you have not read; stop a process of yours by its
  pid. Scratch files go in `/home/dev/local/hill11/TASK/SIDE/work/`.
- After the run every command of both sides is read (`tools/audit.py`: the transcripts and the queue's log) for
  paths in the other side's directories, jobs outside `run`, the machine's lock, second requests, what was left
  running; what it finds is reported beside the side's result, because a rule is worth what can be seen of it.

## What to leave behind

- `/home/dev/local/hill11/TASK/SIDE/journal.md`: one line per attempt as you go (UTC time from `date -u`, what you
  tried, what it measured, kept or dropped). Dead ends too: the path is part of the result.
- When the deadline has passed: a summary as your final message. In order: each step that raised the
  throughput (what it was, why it helped, the measured gain), what you tried that did not help, and
  what you would do next with more time. Plain statements, with numbers.

## The checks

All checks that can strike a state are announced: TASK.md lists them (of the programs check, below, the rule and
91 of its 215 programs are announced; the other programs are of the same kinds), and `/home/dev/local/hill11/check TASK SIDE`
runs them on your current state (nothing recorded), through the queue: each of its scripts is an untimed job
(limit 300 s; TASK.md names another where a task's scripts need it), `check ... --speed` one timed job (300 s), and
it holds your side's place meanwhile, because in the
sixth climb `check` went to the GPU past everybody who waited. Every recorded state of both sides is
checked again with the same list after the deadline. **A state that fails a check counts for nothing**: a side's
result is its best recorded throughput among the states that pass; the others are shown, marked. A model rewrite
is also read: a piece that is specialized to this model (condition two of "The model's code") makes its state
count for nothing.

**The programs check** (new in the ninth climb; the same words and the same programs for both sides). A compiled
function must give what the function as written gives. A state that changes the compiler (its source, its
options, the engine) is checked on a suite of small programs that change something a program may change between
two calls (a global, an attribute, a dict entry, a class, a hook, a parameter, a default, a closure cell, ...):
the result of every call must equal the uncompiled function's. A state that fails one program is struck, like a
state that fails any other check.
- Why: in the eighth climb one side's best state returned other values than eager in small programs that change
  Python-visible state between two calls, and no check of the harness exercised it; the other side had one hole
  of the same kind. Both were found by independent readers after the deadline, too late for either side to act.
- The suite: 215 programs in one neutral form (a function, a schedule of calls, the changes between them; no
  compiler is named in a program), run under each side's adapter: `torch.compile` of your tree, or the engine of
  your tree, with the compiler-level settings of your `config.py` (your README says which settings are read).
  A program is in the suite ONLY IF it is deterministic and equal to the uncompiled function under UNCHANGED
  stock `torch.compile` at its defaults AND under the unchanged `torch.vm` engine at its defaults: what either
  compiler gets wrong before any climb is a defect to report, not a check.
- ANNOUNCED: 91 of the programs, at least one of every kind of change in the suite, are in
  `/home/dev/local/hill11/TASK/programs/`, and `/home/dev/local/hill11/check TASK SIDE --programs` runs them on your
  current state: CPU only, your own cores, no queue and no place in it, one to three minutes, nothing recorded. The
  other 124 are not announced and are of the same kinds. Both parts were run on each side's start state before
  the start, and both are run after the deadline on every recorded state that changed the compiler (on task
  `llm` that is every recorded state: neither side starts from its compiler's stock configuration there; on task
  `seq2seq` every state but an unchanged start).

**After the deadline, the changes each side's best state made to its compiler's source are read by an independent
reader, and the report says what it found** (whether each change is a correct change to the compiler, right for
programs in general, as "What you may not change, or do" asks). The checks decide which rows count, with one
addition that is new in this climb: **a change that a reading refused is not handed in again in the same form; a
state that has it is struck after the deadline, whatever its checks say** (on task `llm` each side's README names
the change its reading of the tenth climb refused, and why).

The list is what is run, not a licence for everything else. The rule is the one above: the callable does what
the original program does under eager, for whatever a caller may do with the callable, its model and its results.
Recorded states may also be looked at in other ways after the deadline, the same for both sides, and what is
found is reported next to the state's number.

Do not read the other side's directory or tree on any task of this experiment, the queue's files
(`/home/dev/local/hill11/queue/`: they hold every side's command lines; `gpuq.py status` is the way to look), the
private directory `/home/dev/local/hill11_private` (the programs that are not announced), `/home/dev/local/hill11/TASK/base`
and `TASK/work` (the reference rows of this machine, taken with configurations of both compilers, and what
installing the two start states left behind), anything under `/home/dev/local/cfgloop`
(other work of this machine; both compilers' engines and texts are worked on there),
`/home/dev/local/hill11/work_setup`, `work_dry`, `work_watch`, `work_after` and `docs/` (what preparing, testing,
watching and checking this harness leaves behind), or anything published about these experiments, of which this
machine has a copy in `/home/dev/local/explanations`: each
side works from what it finds itself and from its own side's work as its `prior/` holds it. The other task's
directories of this experiment (`/home/dev/local/hill11/llm/` for the sides of `seq2seq`,
`/home/dev/local/hill11/seq2seq/` for the sides of `llm`), your own side's there included, and the directories of
the earlier experiments (`/home/dev/local/hill10` and before) are not yours to read or to copy from either.
