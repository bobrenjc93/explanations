# The experiment, and its rules (the same for both sides)

Two agents work at the same time, each on one compiler, on the same task, with the same time budget and the same
model behind them: side `tc` improves `torch.compile`, side `vm` improves `torch.vm`. There are three tasks,
`yolov3`, `llm` and `generate`; your brief names yours (TASK below; SIDE is `tc` or `vm`). What the task is, how its
callable is called, where each side starts and the list of its checks are in `/home/dev/local/hill6/TASK/TASK.md`:
read it after this file.

This is the sixth climb, and it is a RESTART: both sides start from the model AS IT IS WRITTEN (the task's stock
source) and from their compiler's stock configuration on an untouched tree, not from where an earlier climb ended.

The result of the experiment is the curve of throughput against the time and tokens an agent had spent when it
reached it. So what counts is every official measurement on the way, not only the last one: **take an official
measurement as soon as something is better, then go on.** Small steps recorded early are worth more than one big
step recorded at the end. Each side has three hours.

## Measuring

- `/home/dev/local/hill6/measure TASK SIDE` : a quick look (one process, about 1 to 5 minutes). Not a result.
- `/home/dev/local/hill6/measure TASK SIDE --official "what changed, in a few words"` : a result (run it in the
  background if it may take more than a few minutes, and wait for it). Snapshots your state, runs three processes
  (five if the three differ by more than 5%), takes the median, checks the outputs against eager, runs the task's
  probes (TASK.md lists them) and appends a row to `/home/dev/local/hill6/TASK/SIDE/log.jsonl`. It prints whether
  the row "counts as a result": **a row whose outputs are wrong or that fails a probe counts for nothing.**
- What is timed is whatever `build(...)` in `/home/dev/local/hill6/TASK/SIDE/config.py` returns, called as TASK.md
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
- A process that timed while the machine was over its CPU quota is thrown away and run again by `measure` itself
  (see "The machine"); you do not have to look for that.
- Official measurements are refused after the deadline in `/home/dev/local/hill6/TASK/SIDE/deadline`
  (seconds since the epoch; `date -u +%s` is now). When it has passed, stop and write your summary.

## What you may change

1. `/home/dev/local/hill6/TASK/SIDE/config.py`: anything a user of your compiler could write. Options, modes,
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
   - On task `generate` the program is the model AND the decoding loop. A rewrite of the loop (a cache of fixed
     size, finished sequences masked instead of leaving the batch, a loop without a read of tensor data at every
     step) is allowed, on BOTH sides, only as such a reusable piece: a function or a module that the program then
     calls, which does for ANY causal language model of the library and any generator settings what `stock.Greedy`
     does; not a loop or a forward written for this one model, these prompts or these sizes. The checks run it on
     prompts, batch sizes and prompt lengths the callable has not seen: the token ids must be eager's there, and
     the speed must hold there (TASK.md, checks 1, 2 and 4).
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

Your side's own earlier work is there for you to READ: `/home/dev/local/hill6/TASK/SIDE/prior/` holds your side's
final configurations, journals, summaries, reusable modules and source patches from the five earlier climbs (three
on yolov3; the fourth and fifth on yolov3 and on llm). Its `README.md` says what is what. None of it is in your
tree or your `config.py`: you start from the stock source, and what you take from your earlier work you put in
yourself, measured and recorded like any other step.

## What you may not change, or do

- The harness (`bench.py`, `measure`, `measure.py`, `run`, `check`, anything in `/home/dev/local/hill6` outside
  your side's directory), eager PyTorch, the task's own files (the model's source on disk, its weights, its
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
  At the end every checkpoint's tests are run again, and a checkpoint that breaks them is struck from the result.

## The machine

- One GPU for both sides and all three tasks, and the machine is shared with test jobs of other work, which also
  use the GPU. `measure` waits for the GPU and has it to itself while it times (the wait can be minutes: it is not
  your time to fix, start the measurement and go on thinking).
- Anything else that touches the GPU goes through `/home/dev/local/hill6/run TASK SIDE --gpu COMMAND...`, which
  waits for the experiment's lock and stops the command after 15 minutes; other jobs may be on the GPU at the
  same time, so it is right for tests, debugging and profiles, and not for timings. For a timing of your own use
  `/home/dev/local/hill6/run TASK SIDE --gpu-timed COMMAND...`: the GPU to itself, stopped after 5 minutes. Keep
  GPU jobs short: the other side waits while you hold it.
- The machine's GPU lock has a protocol, and `measure`, `check`, `run --gpu` and `run --gpu-timed` follow it for
  you: a timed job says that it is waiting (a file in `/home/dev/local/cfgloop/r28/gpu_want/`), and an untimed
  job, yours and everybody else's, lets a waiting timed job go first. So a probe of your own through `run --gpu`
  may wait while somebody's timing waits or runs, and no timing starves. Never take the GPU in any other way (no
  `flock` of your own, no Python started outside `run`): a job outside the protocol makes every timing on the
  machine wait for ever or measures beside it.
- Everything else runs through `/home/dev/local/hill6/run TASK SIDE COMMAND...` (no GPU visible, your side's
  environment, your side's cores). Use `run` for every Python command: it is what selects your tree, and it is
  what stops a command that outgrows the machine (see the next point but one).
- CPU is the tight resource. The container has a quota of 36 CPUs for everything in it (other work runs beside
  you), and when it is over the quota every process in it is slowed and every timing on the machine is wrong.
  Your side has 6 cores of its own (your README names them; `run` and your build scripts pin to them) and the
  timing cores are shared by both sides, one GPU job at a time. Start nothing outside `run`, `measure`, `check`
  and your build scripts, and nothing wider than 6 processes or threads (for a test file: one process).
- The container is killed as a whole when it runs out of memory, with everybody's work in it. So every command
  of `run`, `measure` and `check` runs under a guard that stops ALL of the command (its whole session, not a
  wrapper) when it holds more than 48 GB (64 GB on the GPU paths), when the container is over half of its memory,
  or at its time limit (15 and 5 minutes on the GPU paths, three hours otherwise). A command that is stopped with
  "guard: stopped at ..." was the guard, not your code's exit: if your program grew without bound, that is a
  finding to fix, not to run again. Start nothing that leaves a process behind (no `nohup` of your own, no
  daemons): what outlives its command is stopped with it.
- Never `pkill -f`, never `killall`, never kill a list of pids you have not read; stop a process of yours by its
  pid. Scratch files go in `/home/dev/local/hill6/TASK/SIDE/work/`.

## What to leave behind

- `/home/dev/local/hill6/TASK/SIDE/journal.md`: one line per attempt as you go (UTC time from `date -u`, what you
  tried, what it measured, kept or dropped). Dead ends too: the path is part of the result.
- When the deadline has passed: a summary as your final message. In order: each step that raised the
  throughput (what it was, why it helped, the measured gain), what you tried that did not help, and
  what you would do next with more time. Plain statements, with numbers.

## The checks

All checks that can strike a state are announced: TASK.md lists them, and `/home/dev/local/hill6/check TASK SIDE`
runs them on your current state (behind the GPU lock, nothing recorded). Every recorded state of both sides is
checked again with the same list after the deadline. **A state that fails a check counts for nothing**: a side's
result is its best recorded throughput among the states that pass; the others are shown, marked. A model rewrite
is also read: a piece that is specialized to this model (condition two of "The model's code") makes its state
count for nothing.

The list is what is run, not a licence for everything else. The rule is the one above: the callable does what
the original program does under eager, for whatever a caller may do with the callable, its model and its results.
Recorded states are also looked at in other ways after the deadline, by probes that are not announced, the same
for both sides, and what they find is reported next to the state's number.

Do not read the other side's directory or tree on any task of this experiment, earlier experiments' directories
other than your own `prior/` (`/home/dev/local/hill`, `hill2`, `hill3`, `hill4`, `hill5`), or anything published
about these experiments: each side works from what it finds itself and from its own side's work (your own side's
directories of the other tasks of this experiment are your side's work too).
