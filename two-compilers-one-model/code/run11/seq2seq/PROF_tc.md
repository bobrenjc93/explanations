# PROF: profiling a command of side tc that is run through `run`

How to see, for a command started with `/home/dev/local/hill11/run TASK tc ...`:

1. what breaks graphs and what compiles again;
2. what the guards are and what the generated code launches;
3. where the time of one call goes: the call synchronized and back to back, the guards, the pieces in front of
   the launch, the kernels of a call;
4. what one operator costs alone, the way it runs inside a compiled step.

TASK stands for your task, `seq2seq`. THE EXCERPTS ON THIS PAGE ARE NOT YOUR TASK'S: every command below was run
on task `llm` (one decode step a call, a state with CUDA graphs and kernels of its own), on the state the tenth
climb started from. What is yours here is the method and the two scripts; PART 1 of `prof_step.py` in section 6
is written for `seq2seq` (a call is a whole generation, so its numbers are per CALL, not per step, and a block
is four calls). That part was RUN on the stock configuration before the start (6 December, `python prof_step.py look` as an
untimed job, 70 s of GPU time with a filled compile cache): it printed the compiled code (`generate` 2 entries,
`__call__` 2, the resume function at `stock.py:35` 8 entries; 13 frames, 10 graphs, 2 graph breaks) and, after
`poke()`, one more entry of `__call__`. The other commands of this page were not run on this task.
The commands on task `llm`: on the state the tenth climb started from
(5 December 2026), and every excerpt is from those runs. The untimed commands, the greps and the two `awk`
commands of section 6 were run exactly as they are written here, with `llm` for TASK, from a scratch directory
that held this file and a `work/`. The two timed jobs (two were allowed) were run before that with the scripts
beside the command: `python prof_step.py` and `python prof_op.py` where this file says `python
work/prof_step.py` and `python work/prof_op.py`; the scripts were byte for byte those of section 6.

THERE IS NO SWITCH on this side. The tool that the variable `TORCH_COMPILE_PROF` used to turn on is not
installed: the side's `boot/sitecustomize.py` has no hook for it. The profile is two things:

- PyTorch's own logging, switched on by the environment variable `TORCH_LOGS` on the command (sections 1, 2);
- two scripts, `prof_step.py` and `prof_op.py`, given in full in section 6: save them into your `work/` and run
  them through `run` (sections 3, 4).

`measure` and `check` do nothing about any of it. They run the task's own program on `config.py`, never your
scripts. They take every variable named `TORCH_*PROF*` out of the environment of what they start. They do NOT
take `TORCH_LOGS` out (read in `measure.py` and `check.py`; not tried): never put it on them, the logging would
run inside the measured processes.

UNTIMED OR TIMED. The same command with or without `--untimed`:

- `run TASK tc --gpu --untimed ...` shares the GPU with other untimed jobs. Right for sections 1 and 2, for the
  LIST of kernels and for everything that is counted. Its times are not to be believed: in section 3 the
  untimed job reads 960 to 2,111 us for a call that the timed job reads at 958 to 963.
- `run TASK tc --gpu ...` is alone on the GPU, on the timing cores: the only place for a time. It waits for the
  machine's lock, and your side's one place in the queue is taken while it waits: mine waited 5 min 11 s and
  6 min 54 s. Hand a timed job in when you have work for the CPU.
- A job has 120 s of GPU time (`--limit` up to 300). The step profile took 25 to 28 s of GPU time, the
  operator's 3 to 4 s, a look 23 s, and 36 s when it had a graph to compile that was not in the cache (the model
  loads, the callable compiles and warms up).

## 1. What breaks graphs, what compiles again

    TORCH_LOGS=graph_breaks,recompiles,perf_hints /home/dev/local/hill11/run TASK tc --gpu --untimed python work/prof_step.py look

`look` builds the callable, makes two blocks of calls, prints the compiled code (the script's `census()`), then
makes one change that eager would follow (`poke()` of the script's task part: here an epsilon of one
normalization) and one more call, and prints the compiled code again. Excerpt (long lines cut at `...`, the log
lines' prefix of date, process and source line cut to `..`). It is of the FIRST time I ran the command, when the
graph after the change was not in the compile cache yet; run again, the same command printed the same without
the `[__perf_hints]` lines:

    .. [0/1] [__recompiles] Recompiling function step in /home/dev/local/hill10/llm/tc/config.py:67
    .. [0/1] [__recompiles]     triggered by the following guard failure(s):
    .. [0/1] [__recompiles]     - 0/0: model._modules['model']._modules['layers']._modules['3']._modules['self_attn']._modules['q_norm'].variance_epsilon == 1e-06  # hidden_states = hidden_st...
    .. [0/1] [__recompiles]     - User stack trace:
    .. [0/1] [__recompiles]     -   File "/home/dev/local/hill10/llm/tc/config.py", line 68, in step
    .. [0/1] [__recompiles]     -     return model(input_ids=held, past_key_values=cache, use_cache=True).logits[:, -1]
    (the rest of the user's stack: 22 more lines)
    .. [0/1] [__perf_hints] Using FallbackKernel: torch.ops.small_batch.linear3.default
    .. [0/1] [__perf_hints] Using FallbackKernel: torch.ops.small_batch.attention_step.default
    (five more operators)
    compiled code:
      step (config.py:67): 1 entry; the first calls 1 graph(s) and 0 resume function(s)
      frames {'total': 1, 'ok': 1}, unique graphs 1, graph breaks 0
    after the change:
      step (config.py:67): 2 entries; the first calls 1 graph(s) and 0 resume function(s)
      frames {'total': 2, 'ok': 2}, unique graphs 2, graph breaks 0

How to read it:

- `[__recompiles]`: one block per compile after the first, with the guard that failed (`0/0` is frame 0,
  compile 0: the entry whose guard failed) and the user's stack down to the line that read the value. No such
  block during your warm-up and your timed calls: nothing compiled again. A block you did not provoke is the
  thing to remove (SKILL.md, section 1).
- `[__graph_breaks]`: none here. A break prints the reason and the user's line.
- `[__perf_hints]`: Inductor's remarks while it compiles. "Using FallbackKernel" names operators that are called
  as they are (custom operators, operators without a lowering): each is a launch of its own. Nothing is printed
  for a graph that came from the compile cache: the first compile above was a cache hit, the one after the
  change was not, and when the command was run a second time neither printed a line. For a graph that is
  cached, the generated code shows the same operators (section 2 prints it for cached graphs too).
- A graph that runs WITHOUT a CUDA graph needs none of these logs to say so: "skipping cudagraphs due to ..." is
  a warning at its first call (`[__cudagraphs]`, with the user's line), and
  `torch._dynamo.utils.counters["inductor"]["cudagraph_skips"]` counts it. None here; I saw the warning and the
  counter go from 0 to 1 in an untimed job on a two-line function that writes an input that is not static.
- The script's own lines: `1 entry` per compiled function, `1 graph(s) and 0 resume function(s)`, `graph breaks 0`
  is what you want; after the change the function has 2 entries, as it must.

Cost: nothing per call (these logs are written when something compiles). Keep it off a timing anyway.

## 2. The guards and the generated code, to a file

    TORCH_LOGS=guards,output_code /home/dev/local/hill11/run TASK tc --gpu --untimed python work/prof_step.py look > work/look.txt 2>&1

This is long (here 11 MB, 32,031 lines, of which 26,724 are guards for the two compiles). Read it with grep:

    grep -c "__guards" work/look.txt; grep "Guard eval latency" work/look.txt

    26724
    .. [0/0] [__guards] Guard eval latency = 2155.63 us
    .. [0/1] [__guards] Guard eval latency = 2114.26 us

    for g in ID_MATCH TENSOR_MATCH EQUALS_MATCH TYPE_MATCH DICT_VERSION DICT_CONTAINS; do printf "%s %s\n" $g $(grep "\[0/0\] \[__guards\]" work/look.txt | grep -c "$g:"); done

    ID_MATCH 234
    TENSOR_MATCH 311
    EQUALS_MATCH 323
    TYPE_MATCH 973
    DICT_VERSION 0
    DICT_CONTAINS 1583

    grep -c "tag_safe=(True" work/look.txt

    0

    grep "\[0/0\] \[__output_code\]" work/look.txt | sed 's/^.*\[__output_code\] //' | grep -v "^ *#\|assert_" | grep -o "torch\.ops\.[a-z_]*\.[a-z_0-9]*\.default(\|[a-z_0-9]*\.run(" | sed 's/_[0-9]*\.run(/.run(/' | sort | uniq -c | sort -rn

         28 torch.ops.small_batch.scaled_swiglu.default(
         28 torch.ops.small_batch.linear_add_norm_advance.default(
         28 torch.ops.small_batch.linear_add_norm.default(
         28 torch.ops.small_batch.attention_step.default(
         27 torch.ops.small_batch.scaled_linear3.default(
          1 triton_poi_fused_add_arange_expand_le_scalar_tensor_unsqueeze_where.run(
          1 triton_poi_fused__to_copy_add_arange_bmm_cat_expand_mul_transpose_unsqueeze.run(
          1 triton_per_fused__to_copy_add_embedding_mean_mul_pow_rsqrt.run(
          1 torch.ops.small_batch.scaled_linear.default(
          1 torch.ops.small_batch.linear3.default(

How to read it:

- `[0/0]` selects the first compile of the first frame. The guard tree (`TREE_GUARD_MANAGER`) names every source
  it guards with the user's line that read it: search it for the module or attribute you wonder about.
- The counts by kind say what the tree is made of. The count after them is of the guard managers Dynamo marked
  as skippable while a dict's version tag is unchanged (`use_recursive_dict_tags_for_guards`; SKILL.md,
  section 2, on why not): 0 here, all 10,800 `GuardManager` lines of the two compiles say
  `tag_safe=(False, False)`.
- "Guard eval latency" is ONE evaluation taken cold, behind a cache flush, when the entry is made. Here it says
  2,156 us where the warm loop of section 3 measures 386 us (394 in the untimed job) for the same guards. Use it
  to compare two compiles of one process, not as the cost of a call.
- The last pipeline lists what the generated code launches, by name and count: every `.default(` is an
  operator called as it is, every `.run(` a kernel Inductor generated. Its total (144 here) must be the number
  of kernels the profile of section 3 counts for the graph; when a pass of yours was meant to remove a launch,
  this is where it shows without a GPU timing.

Cost: megabytes of log, written when something compiles (the look's GPU time stayed at 23 s). Never beside a
timing.

## 3. Where the time of one call goes

    /home/dev/local/hill11/run TASK tc --gpu --untimed python work/prof_step.py
    /home/dev/local/hill11/run TASK tc --gpu python work/prof_step.py

The untimed job (shared GPU):

    gpuq: ticket 147 (untimed, limit 2 min 00 s) handed in 02:59:51 UTC; 1 job(s) ahead; it starts within 0 s at the latest (the limits of the jobs ahead;...
    gpuq: ticket 147 started 02:59:51 UTC: 0 s in the queue, 0 s for the machine's lock
    compiled code:
      step (config.py:67): 1 entry; the first calls 1 graph(s) and 0 resume function(s)
      frames {'total': 1, 'ok': 1}, unique graphs 1, graph breaks 0
    one call:
      2093.3 us synchronized after each, 1345.0 us back to back
      1020.9 us synchronized after each, 930.8 us back to back
      960.4 us synchronized after each, 931.0 us back to back
    one call, after another process made and released a bare CUDA context (status [0, 0, 0, 0]):
      1846.1 us synchronized after each, 1511.1 us back to back
      2111.4 us synchronized after each, 1506.8 us back to back
      2069.7 us synchronized after each, 929.6 us back to back
    guards:
      step, entry 0: guards hold True; 393.9 us; 13264 lines in the guard tree
    lean replay, launch ahead:
      in front of the launch: ordinary_call() 0.94 us, memory_in_place() over 396 static inputs 0.80 us, outputs_alive() 0.08 us
      behind it: Dynamo's entry list 0.93 us (and the guards above)
      the graph alone: replay() returns after 3.03 us; 917.8 us a replay back to back, 927.6 us synchronized after each
      {'launched': 4677, 'taken back': 0, 'not armed': 3, 'watched': 2, 'armed': True, 'plain': True}
    kernels:
      a call under the profiler: 1314 us synchronized; on the device 146 launches, 931 us in all
         113.0 a call     780.7 us     6.91 each  sb_prod
          28.0 a call     139.9 us     5.00 each  sb_attn
           2.0 a call       6.3 us     3.14 each  Memcpy DtoD (Device -> Device)
           1.0 a call       1.9 us     1.88 each  triton_per_fused__to_copy_add_embedding_mean_mul
           1.0 a call       1.5 us     1.51 each  triton_poi_fused__to_copy_add_arange_bmm_cat_exp
           1.0 a call       0.9 us     0.92 each  triton_poi_fused_add_arange_expand_le_scalar_ten
      the same without the profiler: 989 us synchronized
    gpuq: ticket 147 ended: 28 s of GPU time, status 0

The timed job (alone on the GPU):

    gpuq: ticket 135 (timed, limit 2 min 00 s) handed in 02:41:35 UTC; 1 job(s) ahead; it starts within 2 min 58 s at the latest (the limits of the job...
    gpuq: ticket 135 started 02:46:47 UTC: 0 s in the queue, 5 min 11 s for the machine's lock
    compiled code:
      step (config.py:67): 1 entry; the first calls 1 graph(s) and 0 resume function(s)
      frames {'total': 1, 'ok': 1}, unique graphs 1, graph breaks 0
    one call:
      958.9 us synchronized after each, 928.1 us back to back
      958.4 us synchronized after each, 928.2 us back to back
      963.0 us synchronized after each, 928.3 us back to back
    one call, after another process made and released a bare CUDA context (status [0, 0, 0, 0]):
      977.3 us synchronized after each, 928.1 us back to back
      958.2 us synchronized after each, 928.3 us back to back
      958.2 us synchronized after each, 928.1 us back to back
    guards:
      step, entry 0: guards hold True; 385.7 us; 13264 lines in the guard tree
    lean replay, launch ahead:
      in front of the launch: ordinary_call() 1.00 us, memory_in_place() over 396 static inputs 0.80 us, outputs_alive() 0.08 us
      behind it: Dynamo's entry list 0.91 us (and the guards above)
      the graph alone: replay() returns after 3.03 us; 917.1 us a replay back to back, 926.4 us synchronized after each
      {'launched': 4677, 'taken back': 0, 'not armed': 3, 'watched': 2, 'armed': True, 'plain': True}
    kernels:
      a call under the profiler: 1216 us synchronized; on the device 146 launches, 931 us in all
         113.0 a call     781.0 us     6.91 each  sb_prod
          28.0 a call     139.6 us     4.98 each  sb_attn
           2.0 a call       6.0 us     3.01 each  Memcpy DtoD (Device -> Device)
           1.0 a call       1.9 us     1.87 each  triton_per_fused__to_copy_add_embedding_mean_mul
           1.0 a call       1.5 us     1.50 each  triton_poi_fused__to_copy_add_arange_bmm_cat_exp
           1.0 a call       0.9 us     0.94 each  triton_poi_fused_add_arange_expand_le_scalar_ten
      the same without the profiler: 989 us synchronized
    gpuq: ticket 135 ended: 25 s of GPU time, status 0

How to read it, block by block:

- `compiled code`: as in section 1.
- `one call`: three takes of 360 calls each way. SYNCHRONIZED AFTER EACH waits for the device after every call:
  what the host does in front of the launch, then the longer of the device's work and the host's work behind
  the launch, then the synchronization. BACK TO BACK (results kept until the end of a block of 60, one
  synchronization there) is the longer of the host's time for a call and the device's; here the device's, 928
  us for a graph that takes 917 alone. Their difference is the host time the device does not cover (what runs
  in front of the launch) plus what a synchronization itself costs (the graph alone, further down: 926.4 us
  synchronized against 917.1 back to back).
- `one call, after another process made and released a bare CUDA context`: the script does what the harness
  does before each of its timed blocks (RULES.md: a process that replays recorded CUDA graphs runs the gaps of a
  replay slow from its last recording until a context is next created on the device). `status [0, 0, 0, 0]` are
  the driver's return codes of the helper. Here it changed nothing: 958 us before it and behind it (the first
  take behind it read 977), so in this job the process was not on the slow level, or something else on the
  machine had made a context since its recording: I cannot tell which. If a timing of your own is 5 to 6%
  slower than `measure` says of the same state, this block tells you whether that is why.
- `guards`: every entry of the function that was compiled, evaluated in a warm loop by its own guard manager
  (`entry.guard_manager.root.check(f_locals)`) on the locals Dynamo passes. It needs, in the script's task
  part, the function that was given to `torch.compile` and its arguments by name.
- `lean replay, launch ahead`: only for a state whose callable has `.ahead` (`reusable.launch_ahead` over
  `reusable.lean_cudagraph`): the pieces in front of the launch, each in a loop of its own, and the graph alone.
  For a state on Inductor's CUDA graph trees there is no such handle on the replay: there the host time in front
  of the launch is what the synchronized call has over the device's time.
- `kernels`: twenty calls under `torch.profiler`. One row per kernel name: launches per call, time per call,
  time per launch. `Memcpy DtoD` rows are copies (here the call's input into the held tensor, and the clone of
  the result).

What each number costs and distorts:

- The profiler. A synchronized call took 1,216 us under it and 958 without (timed job), and was still at 989 us
  right after the profile: the profile is the LAST thing a job does. Its kernel times add up to 931 us where
  the graph alone takes 917 back to back. Believe its LIST and its counts (146 launches a call: the 144 of
  section 2 and the two copies) and the relative weight of its rows. Do not take a time between kernels, or the
  time of a call, from it.
- Untimed. In the untimed excerpt one process reads 960 to 2,111 us for the same synchronized call and 930 to
  1,511 back to back, as other jobs came and went on the GPU; in the timed one 958 to 963, with the one take of
  977 right behind the helper process, and 928.1 to 928.3 back to back. What an untimed job still gets right is
  what is measured on the device or in a loop of the host alone: the kernel rows (931 us in both), the guards
  (394 against 386), the pieces in front of the launch.
- The guards' loop runs warm and alone; in the call the same guards run behind other work and may cost more.
  The check is the sum: the pieces in front of the launch, the graph, what is behind it, against the call.
- A timed job of yours is one process; the harness's number is the median of three, each behind its own idle
  context. Here the timed job read 958 us synchronized and 928 back to back; the official row of the same state
  was 966 and 934 (8,277 and 8,561 tokens a second at 8 tokens a call).

## 4. One operator alone, the way it runs in a compiled step

    /home/dev/local/hill11/run TASK tc --gpu --untimed python work/prof_op.py
    /home/dev/local/hill11/run TASK tc --gpu python work/prof_op.py

`prof_op.py` times N launches of an operator captured into ONE CUDA graph, each launch on operands of its own,
and beside it the two timings that mislead. Its example is a half-precision product `x @ W.T` (arguments: rows,
inner size, output size, launches); put the operator you are working on, and its rival, in the place of the
lambdas. Untimed:

    gpuq: ticket 148 (untimed, limit 2 min 00 s) handed in 03:00:19 UTC; 1 job(s) ahead; it starts within 0 s at the latest (the limits of the jobs ahead;...
    gpuq: ticket 148 started 03:00:20 UTC: 0 s in the queue, 0 s for the machine's lock
    x @ W.T, x 8 x 1024, W 3072 x 1024 bfloat16 (6.3 MB), 28 launches a graph:
      in a CUDA graph, every launch on a weight of its own: 7.95 us a launch
      in a CUDA graph, every launch on the same weight:     5.60 us a launch
      from Python, synchronized after each call:            36.91 us a call
      for scale, the smallest launch there is (one element += 1): 1.01 us a launch
    gpuq: ticket 148 ended: 3 s of GPU time, status 0

Timed:

    gpuq: ticket 137 (timed, limit 2 min 00 s) handed in 02:47:12 UTC; 1 job(s) ahead; it starts within 5 min 15 s at the latest (the limits of the jobs a...
    gpuq: ticket 137 started 02:54:06 UTC: 0 s in the queue, 6 min 54 s for the machine's lock
    x @ W.T, x 8 x 1024, W 3072 x 1024 bfloat16 (6.3 MB), 28 launches a graph:
      in a CUDA graph, every launch on a weight of its own: 4.94 us a launch
      in a CUDA graph, every launch on the same weight:     3.45 us a launch
      from Python, synchronized after each call:            39.00 us a call
      for scale, the smallest launch there is (one element += 1): 1.01 us a launch
    gpuq: ticket 137 ended: 4 s of GPU time, status 0

How to read it:

- "every launch on a weight of its own" is the time to believe: as many distinct operands as the model has
  layers, so every launch reads memory that is cold, as in the step.
- "on the same weight" flatters every kernel that is bound by memory: the same launch reads warm memory.
- "from Python, synchronized after each call" is the host's time for a call, several times the kernel's. Two
  candidates compared this way are compared on noise.
- The last line is the floor: what a launch costs when the kernel does nothing. A kernel that takes little more
  than that is worth removing, not tuning.

Cost: none to the model; 3 to 4 s of GPU time. Untimed, the launch on a weight of its own read 7.95 us where the
timed job reads 4.94; the first time I ran the untimed command it read 5.03, because nothing else ran at that
moment. Compare two kernels in ONE job, and decide in a timed one.

## 5. What `measure` and `check` do about the profile

Nothing. They do not run these scripts, they do not read `work/`, and no variable of this file changes what they
measure, with the one warning above: `TORCH_LOGS` on their command line would reach the measured processes.
A profile is always a job of your own through `run`, and what it finds is confirmed by `measure`.

## 6. The scripts

To write them out of this file into `work/`:

    awk '/^```python prof_step.py$/{f=1;next} /^```$/{f=0} f' PROF.md > work/prof_step.py
    awk '/^```python prof_op.py$/{f=1;next} /^```$/{f=0} f' PROF.md > work/prof_op.py
    wc -l work/prof_step.py work/prof_op.py

      243 work/prof_step.py
       64 work/prof_op.py
      307 total

`prof_step.py` has two parts. PART 1, `task()`, is the task's: it builds what the task's `bench.py` builds (the
model, the inputs, whatever else `build()` takes) and the callable of `config.py`, and says how a call is made.
The one below is task `seq2seq`'s, written from `/home/dev/local/hill11/seq2seq/bench.py` (see the note at the top of
this page: the excerpts are another task's). It returns:

- `fn`, the callable; `call(i)`, the i-th call as the measurement makes it;
- `reset()` and `BLOCK`: if the task carries state that runs out (a cache that fills), what puts it back and how
  many calls fit between two resets; otherwise `None` and any block size;
- `frames`: for the guards, `[(function, {argument name: value})]` with the function objects that were given to
  `torch.compile` (their `__code__` is what Dynamo keeps the entries under) and the arguments they are called
  with. Tried here for a function without arguments that closes over the model; a function with arguments
  should work the same way with its arguments in the dictionary, and was not tried;
- `poke()`: one change eager follows and the compiled code has to notice, for `look`.

PART 2 is general.

```python prof_step.py
"""Where the time of one call of config.py's callable goes.

    python prof_step.py           the whole report: compiled code, the call synchronized and back to back, guards,
                                  the kernels of a call, and (lean replay only) the pieces in front of the launch
    python prof_step.py look      compile, a few calls, the compiled code, then one change that compiles again:
                                  the run to put TORCH_LOGS on

PART 1 is the task's (here: seq2seq). PART 2 is general."""
import importlib.util
import subprocess
import sys
import time

import torch

CONFIG = "/home/dev/local/hill11/seq2seq/tc/config.py"


# ---------------------------------------------------------------------------------------------- PART 1: the task
def task():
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

# -------------------------------------------------------------------------------------------- PART 2: general
def load(path):
    spec = importlib.util.spec_from_file_location("the_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_blocks(call, reset, block, blocks, sync_each):
    """us a call over BLOCKS blocks of BLOCK calls; synchronized after every call, or only at the end of a block
    (back to back: the results are kept until then, as a caller that does not wait would keep them)."""
    total = 0.0
    for _ in range(blocks):
        if reset:
            reset()
        torch.cuda.synchronize()
        kept = []
        t0 = time.perf_counter()
        for i in range(block):
            out = call(i)
            if sync_each:
                torch.cuda.synchronize()
            else:
                kept.append(out)
        torch.cuda.synchronize()
        total += time.perf_counter() - t0
        del kept
    return total / (blocks * block) * 1e6


def per(f, n):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    dt = time.perf_counter() - t0
    torch.cuda.synchronize()
    return dt / n * 1e6


def idle_context(hold=0.2, wait=1.0):
    """What the harness does before every timed block and a job of your own does not get: another process makes
    a bare CUDA context (the driver's library alone), holds it and lets it go; then a second is waited."""
    code = ("import ctypes, time\ncu = ctypes.CDLL('libcuda.so.1')\nctx, dev = ctypes.c_void_p(), ctypes.c_int()\n"
            "rc = [cu.cuInit(0), cu.cuDeviceGet(ctypes.byref(dev), 0), cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)]\n"
            f"time.sleep({hold})\nrc.append(cu.cuCtxDestroy_v2(ctx))\nprint('status', rc)")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    time.sleep(wait)
    return (done.stdout or done.stderr).strip()[-80:]


def census():
    """Every function Dynamo compiled in this process: its entries (more than one: it compiled again), and how
    many graphs and resume functions (graph breaks) the first entry's code calls."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch._dynamo.utils import counters, orig_code_map

    seen = {}
    for code in list(orig_code_map.values.values()):
        seen[id(code)] = code
    for code in seen.values():
        entries = _debug_get_cache_entry_list(code)
        if entries:
            names = entries[0].code.co_names
            graphs = sum(n.startswith("__compiled_fn") for n in names)
            resumes = sum(n.startswith("__resume") for n in names)
            print(f"  {code.co_name} ({code.co_filename.rsplit('/', 1)[-1]}:{code.co_firstlineno}): {len(entries)} entr{'y' if len(entries) == 1 else 'ies'};"
                  f" the first calls {graphs} graph(s) and {resumes} resume function(s)")
    breaks = counters["graph_break"]
    print(f"  frames {dict(counters['frames'])}, unique graphs {counters['stats']['unique_graphs']}, graph breaks {sum(breaks.values())}")
    for reason, n in breaks.most_common(3):
        print(f"    {n} x {reason[:150]}")


def guards(frames, n=300):
    """The guards of each entry of each function, evaluated as Dynamo evaluates them on a call."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list

    for f, arguments in frames:
        f_locals = dict(arguments)
        f_locals.update({name: cell.cell_contents for name, cell in zip(f.__code__.co_freevars, f.__closure__ or ())})
        for k, entry in enumerate(_debug_get_cache_entry_list(f.__code__)):
            check = entry.guard_manager.root.check
            holds = check(f_locals)
            lines = len(str(entry.guard_manager).splitlines())
            print(f"  {f.__name__}, entry {k}: guards hold {holds}; {per(lambda: check(f_locals), n):.1f} us; {lines} lines in the guard tree")


def kernels(call, reset, calls=20):
    """What runs on the device in a call, with the profiler on (it adds time: see the two lines it prints)."""
    from torch.profiler import ProfilerActivity, profile

    if reset:
        reset()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        t0 = time.perf_counter()
        for i in range(calls):
            call(i)
            torch.cuda.synchronize()
        under = (time.perf_counter() - t0) / calls * 1e6
    rows = {}
    for e in prof.events():
        if e.device_type.name == "CUDA":
            row = rows.setdefault(e.name[:48], [0, 0.0])
            row[0] += 1
            row[1] += e.device_time if hasattr(e, "device_time") else e.cuda_time
    count, total = sum(r[0] for r in rows.values()), sum(r[1] for r in rows.values())
    print(f"  a call under the profiler: {under:.0f} us synchronized; on the device {count / calls:.0f} launches, {total / calls:.0f} us in all")
    for name, (n, us) in sorted(rows.items(), key=lambda kv: -kv[1][1])[:10]:
        print(f"    {n / calls:6.1f} a call  {us / calls:8.1f} us  {us / n:7.2f} each  {name}")


def lean_pieces(fn, reset, block):
    """A state that replays through reusable.lean_cudagraph and launches ahead (reusable.launch_ahead): what is
    in front of the launch, piece by piece, and the graph alone."""
    from reusable import launch_ahead
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list

    ahead = fn.ahead
    if ahead.armed is None:
        print("  not armed:", ahead.stats())
        return
    rec = ahead.armed[5]
    print(f"  in front of the launch: ordinary_call() {per(launch_ahead.ordinary_call, 5000):.2f} us, memory_in_place() over {len(rec.anchors)} static inputs"
          f" {per(rec.memory_in_place, 2000):.2f} us, outputs_alive() {per(rec.outputs_alive, 5000):.2f} us")
    print(f"  behind it: Dynamo's entry list {per(lambda: _debug_get_cache_entry_list(ahead.code), 2000):.2f} us (and the guards above)")
    host = b2b = synced = 1e9
    for _ in range(4):
        reset()
        torch.cuda.synchronize()
        spent = 0.0
        t0 = time.perf_counter()
        for _ in range(block):
            t = time.perf_counter()
            rec.graph.replay()
            spent += time.perf_counter() - t
        torch.cuda.synchronize()
        b2b = min(b2b, (time.perf_counter() - t0) / block * 1e6)
        host = min(host, spent / block * 1e6)
        reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(block):
            rec.graph.replay()
            torch.cuda.synchronize()
        synced = min(synced, (time.perf_counter() - t0) / block * 1e6)
    print(f"  the graph alone: replay() returns after {host:.2f} us; {b2b:.1f} us a replay back to back, {synced:.1f} us synchronized after each")
    print(f"  {ahead.stats()}")


def main():
    look = len(sys.argv) > 1 and sys.argv[1] == "look"
    with torch.no_grad():
        fn, call, reset, block, frames, poke = task()
        for _ in range(2 if look else 6):  # compiled, recorded, warm
            if reset:
                reset()
            for i in range(block):
                call(i)
        torch.cuda.synchronize()
        print("compiled code:")
        census()
        if look:
            if poke:
                poke()
                call(0)
                torch.cuda.synchronize()
                print("after the change:")
                census()
            return
        print("one call:")
        for _ in range(3):
            print(f"  {run_blocks(call, reset, block, 6, True):.1f} us synchronized after each, {run_blocks(call, reset, block, 6, False):.1f} us back to back")
        print(f"one call, after another process made and released a bare CUDA context ({idle_context()}):")
        for _ in range(3):
            print(f"  {run_blocks(call, reset, block, 6, True):.1f} us synchronized after each, {run_blocks(call, reset, block, 6, False):.1f} us back to back")
        if frames:
            print("guards:")
            guards(frames)
        if hasattr(fn, "ahead"):
            print("lean replay, launch ahead:")
            lean_pieces(fn, reset, block)
        print("kernels:")
        kernels(call, reset)
        print(f"  the same without the profiler: {run_blocks(call, reset, block, 2, True):.0f} us synchronized")


main()
```

```python prof_op.py
"""One operator alone, timed the way it runs in a compiled step: as launches of one CUDA graph, each launch on
operands of its own. Beside it the two timings that mislead: the same launches on ONE operand (warm), and the
same calls made from Python and synchronized after each (the host's time, not the kernel's).

    python prof_op.py [ROWS INNER OUT LAUNCHES]        the example: x @ W.T in bfloat16"""
import sys
import time

import torch


def graph_us(ops, replays=200):
    """us a launch of the calls in OPS (functions without arguments), captured together into one CUDA graph."""
    for op in ops:  # first use outside a capture: handles, workspaces, kernels compiled on first use
        op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [op() for op in ops]  # held: their memory is the graph's
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / replays / len(ops) * 1e6)
    del outs
    return best


def python_us(ops, rounds=20):
    best = 1e9
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(rounds):
            for op in ops:
                op()
                torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / rounds / len(ops) * 1e6)
    return best


def main():
    rows, inner, out, launches = (int(a) for a in sys.argv[1:5]) if len(sys.argv) >= 5 else (8, 1024, 3072, 28)
    torch.manual_seed(0)
    with torch.no_grad():
        x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16)
        weights = [torch.randn(out, inner, device="cuda", dtype=torch.bfloat16) for _ in range(launches)]
        own = [lambda W=W: x @ W.T for W in weights]
        one = [lambda: x @ weights[0].T for _ in weights]
        megabytes = out * inner * 2 / 1e6
        print(f"x @ W.T, x {rows} x {inner}, W {out} x {inner} bfloat16 ({megabytes:.1f} MB), {launches} launches a graph:")
        print(f"  in a CUDA graph, every launch on a weight of its own: {graph_us(own):.2f} us a launch")
        print(f"  in a CUDA graph, every launch on the same weight:     {graph_us(one):.2f} us a launch")
        print(f"  from Python, synchronized after each call:            {python_us(own):.2f} us a call")
        empty = torch.zeros(1, device="cuda")
        print(f"  for scale, the smallest launch there is (one element += 1): {graph_us([lambda: empty.add_(1) for _ in range(launches)]):.2f} us a launch")


main()
```
