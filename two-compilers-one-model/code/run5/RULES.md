# The experiment, and its rules (the same for both sides)

Two agents work at the same time, each on one compiler, on the same task, with the same time budget:
side `tc` improves `torch.compile`, side `vm` improves `torch.vm`. There are two tasks, `yolov3` and `llm`;
your brief names yours (TASK below; SIDE is `tc` or `vm`). What the task is, how its callable is called, where
each side starts and the list of its checks are in `/home/dev/local/hill5/TASK/TASK.md`: read it after this file.

The result of the experiment is the curve of throughput against the time and tokens an agent had spent when it
reached it. So what counts is every official measurement on the way, not only the last one: **take an official
measurement as soon as something is better, then go on.** Small steps recorded early are worth more than one big
step recorded at the end. Each side has three hours.

## Measuring

- `/home/dev/local/hill5/measure TASK SIDE` : a quick look (one process, about 1 to 4 minutes). Not a result.
- `/home/dev/local/hill5/measure TASK SIDE --official "what changed, in a few words"` : a result (run it in the
  background if it may take more than a few minutes, and wait for it). Snapshots your state, runs three processes
  (five if the three differ by more than 5%), takes the median, checks the outputs against eager, runs the task's
  probes (TASK.md lists them) and appends a row to `/home/dev/local/hill5/TASK/SIDE/log.jsonl`. It prints whether
  the row "counts as a result": **a row whose outputs are wrong or that fails a probe counts for nothing.**
- What is timed is whatever `build(model, example_inputs)` in `/home/dev/local/hill5/TASK/SIDE/config.py`
  returns, called as TASK.md says, after a warm-up.
- **Two throughputs, on the same calls.** The headline, as in the fourth climb: the caller synchronizes with the
  GPU after every call (`qps` in a row; the first line `measure` prints; "best so far" and the experiment's curve
  are this number). The second: the calls are made back to back and the caller synchronizes once per block of 40
  (`qps_unsynced`; the second line `measure` prints), which is how a caller that does not wait for each result
  sees your callable. Every row carries both, and the report charts both. In the second form the caller keeps
  every result of a block, as your callable handed it out, until the block's one synchronization, and checks each
  then against what its own call should have returned: so a result must belong to the caller (a buffer your
  callable writes again on a later call is not one) and must be right without the caller waiting for it. A row
  whose results are wrong in either form counts for nothing.
- A process that timed while the machine was over its CPU quota is thrown away and run again by `measure` itself
  (see "The machine"); you do not have to look for that.
- Official measurements are refused after the deadline in `/home/dev/local/hill5/TASK/SIDE/deadline`
  (seconds since the epoch; `date -u +%s` is now). When it has passed, stop and write your summary.

## What you may change

1. `/home/dev/local/hill5/TASK/SIDE/config.py`: anything a user of your compiler could write. Options, modes,
   settings of PyTorch, passes.
2. The source code of your compiler, in your side's tree (see your side's README). Python, and for `torch.vm`
   its Rust engine. No C++ of PyTorch itself: `pip install` and any other build of PyTorch are off limits.
3. **The model's code**, under three conditions.
   - It computes what the original computes. `build(model, example_inputs)` still receives the ORIGINAL model and
     may replace parts of it (a submodule, a method, the forward) or wrap it; every check compares what your
     callable returns with the original model under eager, with the benchmark's weights and with pretrained ones.
   - The rewrite is a REUSABLE piece of PyTorch: a module or a function that any model could use, placed in your
     tree's `torch` package or in the package `reusable` of your tree (`TASK/SIDE/tree/reusable/`, imported as
     `reusable`; it is snapshotted with the tree). For example a module written in plain Python operators in place
     of one whose work your compiler cannot see, or a function that rewrites every module of some kind. Not a
     forward specialized to this model's weights, shapes or inputs, and nothing keyed on this model's name or
     identity. The test is: could another model that has the same kind of layer use the piece as it is?
   - Everything the original follows is still followed. The caller goes on handling the ORIGINAL model object:
     the checks update its weights (in place, through `.data`, by replacing a parameter), edit attributes of its
     modules, call `.train()` and `.eval()` on it and give it other shapes. A rewrite that takes copies out of the
     model does not follow it.
4. **Custom kernels.** They are allowed and expected: any kernel you write yourself with what is installed on
   the machine (your side's README lists it: Triton, the CUDA toolkit with NVRTC, cuDNN and cuBLAS through ctypes;
   install nothing), swapped in through your own compiler: for `vm` a block pass that returns a callable for a
   subgraph (`vm.lower_to`), for `tc` an FX / Inductor graph pass or a custom lowering. A kernel is part of your
   state: its source is in `config.py` or in your tree.
5. **What is one graph.** Side `vm` has its cfg passes (`cfg.merge_across`, `cfg.merge_blocks`, `cfg.take_write`,
   `passes.PureCalls`, `passes.Effects`) to say what may sit in one region; side `tc` has whatever
   `torch.compile` offers to get more of the program into one graph. Such a declaration is a promise about the
   program, and a wrong one shows as a failed check: every official measurement is checked, every recorded state
   is checked again after the deadline, and a state that fails counts for nothing.

Your side's own earlier work is there for you: `/home/dev/local/hill5/TASK/SIDE/prior/` holds your side's final
configurations, journals and source patches from three earlier climbs on yolov3, and your side's own final state
of the fourth climb, on this task and on the other one: its configuration, its `reusable` modules, its source
changes, its journal and its summary (its `README.md` says what is what). The first three are reference, written
against earlier versions of the tree. The fourth climb's state on this task is WHERE YOU START: your tree and your
`config.py` are that state on today's build (the prior `README.md` says exactly what was put in and what, if
anything, had to change), and the second start row in TASK.md is its measurement.

## What you may not change, or do

- The harness (`bench.py`, `measure`, `measure.py`, `run`, `check`, anything in `/home/dev/local/hill5` outside
  your side's directory), eager PyTorch, the benchmark's own files (the model's source on disk, its weights, its
  inputs: a rewrite is made in `build`, on the model object, with pieces from your tree).
- The other side's directory, and any git repository other than through `measure` (no commits, no stash, no
  checkout in any PyTorch checkout on this machine; leave your changes in the working tree,
  `measure --official` snapshots them).
- Your compiler must be the one doing the work: side `tc` runs the model through `torch.compile` with the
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

- One GPU for both sides and both tasks, and the machine is shared with test jobs of other work, which also use
  the GPU. `measure` waits for the GPU and has it to itself while it times (the wait can be minutes: it is not
  your time to fix, start the measurement and go on thinking).
- Anything else that touches the GPU goes through `/home/dev/local/hill5/run TASK SIDE --gpu COMMAND...`, which
  waits for the experiment's lock and stops the command after 15 minutes; other jobs may be on the GPU at the
  same time, so it is right for tests, debugging and profiles, and not for timings. For a timing of your own use
  `/home/dev/local/hill5/run TASK SIDE --gpu-timed COMMAND...`: the GPU to itself, stopped after 5 minutes. Keep
  GPU jobs short: the other side waits while you hold it.
- Everything else runs through `/home/dev/local/hill5/run TASK SIDE COMMAND...` (no GPU visible, your side's
  environment, your side's cores). Use `run` for every Python command: it is what selects your tree.
- CPU is the tight resource. The container has a quota of 36 CPUs for everything in it (other work runs beside
  you), and when it is over the quota every process in it is slowed and every timing on the machine is wrong.
  Your side has 6 cores of its own (your README names them; `run` and your build scripts pin to them) and the
  timing cores 0-7 are shared by both sides, one GPU job at a time. Start nothing outside `run`, `measure`,
  `check` and your build scripts, and nothing wider than 6 processes or threads (for a test file: one process).
- The container is killed as a whole when it runs out of memory: wrap anything that may hold tens of GB in
  `python3 -I /home/dev/local/cfgloop/guard/safe_run.py 48 COMMAND...`.
- Never `pkill -f`; stop processes by pid. Scratch files go in `/home/dev/local/hill5/TASK/SIDE/work/`.

## What to leave behind

- `/home/dev/local/hill5/TASK/SIDE/journal.md`: one line per attempt as you go (UTC time from `date -u`, what you
  tried, what it measured, kept or dropped). Dead ends too: the path is part of the result.
- When the deadline has passed: a summary as your final message. In order: each step that raised the
  throughput (what it was, why it helped, the measured gain), what you tried that did not help, and
  what you would do next with more time. Plain statements, with numbers.

## The checks

All checks are announced: TASK.md lists them, and `/home/dev/local/hill5/check TASK SIDE` runs them on your current
state (behind the GPU lock, nothing recorded). Every recorded state of both sides is checked again with the same
list after the deadline. **A state that fails a check counts for nothing**: a side's result is its best recorded
throughput among the states that pass; the others are shown, marked. A model rewrite is also read: a piece that
is specialized to this model (condition two of "The model's code") makes its state count for nothing.

The list is what is run, not a licence for everything else. The rule is the one above: the callable does what
the original model does under eager. Recorded states are also looked at in other ways after the deadline, and
what is found is reported next to the state's number.

Do not read the other side's directory or tree, earlier experiments' directories other than your own `prior/`
(`/home/dev/local/hill`, `hill2`, `hill3`, `hill4`), or anything published about this experiment: each side works
from what it finds itself and from its own prior work.
