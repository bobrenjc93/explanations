# THE SKILL: raising a model's measured throughput with torch.compile without shipping a wrong result

Written for any model. It is method, not a recipe: each technique comes with what it assumes and how to verify
that assumption on YOUR model. Where a module of `reusable/` is named, it is one way the technique was built,
with the conditions it was built under; it is not the answer to your task. The experience behind it: nine climbs
of this side on three inference tasks (one step of an autoregressive model that writes a cache in place, a whole
generation loop around such a step, a convolutional detector), all half precision on one GPU. A training step was
never taken past the stock configuration here; section 10 says what little is known.

## 0. The method on one page

A call of a compiled callable costs, in this order:

1. host time before the device starts: `torch.compile`'s wrapper, Dynamo's lookup of the compiled entry and the
   evaluation of its GUARDS, the generated code that gathers the graph's inputs, the CUDA graph machinery's own
   checks and input copies, the launch;
2. device time: the kernels, and what lies between them (launch cost, gaps, memory traffic);
3. what the caller does with the result (a clone, a read back to the host).

Which of these is large depends on the model, and the work is different for each. A model of a few heavy kernels
(a detector at a large batch) is kernel-bound: the host is a few percent. A model of hundreds or thousands of
small kernels (one step of a decoder at a small batch) is launch-bound in the stock configuration, and host-bound
as soon as CUDA graphs have removed the launches. Find out which you have before you change anything (section 4).

The loop that worked, every time:

    measure -> find the largest piece -> change ONE thing -> verify it (unit, in the model, the checks)
            -> record it -> profile again (the largest piece is now another one)

Rules that cost a climb when they were broken:

- A state counts only when it is RIGHT: against eager on the task's inputs, after every change of state eager
  would follow, with results kept across calls, for a second callable (section 7). A right state at two thirds of
  the speed is worth more than a wrong one.
- Verify before you measure officially. Every row that was handed in "to save time" before its verification job
  either failed in the measurement or had to be withdrawn.
- Count that an optimization FIRES. A pass that matched nothing, a kernel whose launch was refused and fell back,
  a launch-ahead that never launched: each looked like "no effect" and was a bug. Every mechanism needs a counter.
- A measured gain inside the run-to-run spread is "harmless", not "helps". Know your spread (take the same state
  twice) before you believe a percent.
- Keep a recorded fallback: the last state that passed everything, byte for byte. Restore the tree to it after a
  dropped trial and compare the files; do not trust that you undid every edit.
- Re-test what you dropped when the regime changes. A leaner replay path gained nothing while the step was long
  and several percent once the step was short; an own kernel lost to the vendor library at full batch and won once
  it could skip rows. "Did not pay" is a statement about one state.

## 1. One graph per call, and keep it

What you want: every call of the callable runs exactly one compiled graph (or a fixed, small number), found by
one lookup, and no call after the warm-up compiles anything.

HOW TO SEE WHAT YOU HAVE

- `TORCH_LOGS=graph_breaks,recompiles` on the command: one line per graph break with the user line that caused
  it, one per recompile with the guard that failed. No line: no break, no recompile. (`perf_hints` adds
  Inductor's remarks while it compiles, among them every operator it calls as it is instead of generating
  code for it.)
- In the process: `torch._dynamo.utils.counters` (`["frames"]`, `["stats"]["unique_graphs"]`,
  `["graph_break"]`), `torch._dynamo.explain(fn)(*args)`, and the compiled entries of a function,
  `torch._dynamo.eval_frame._debug_get_cache_entry_list(fn.__code__)`: more than one entry means it compiled
  again; `__resume...` names in an entry's `code.co_names` mean a graph break. PROF.md has this as a script.
- By timing: the first call after ANY change of setting (another shape, another batch, one stop token instead of
  two, a longer cache). A first call that takes seconds is a compile in the middle of traffic, whatever the logs
  of your warm-up said.
- `torch.compile(..., fullgraph=True)` while you develop turns a break into an error with a stack.
  `torch._dynamo.config.error_on_recompile = True` does the same for a recompile.

GRAPH BREAKS. The usual causes are data-dependent Python: `if tensor.any():`, `.item()`, `.tolist()`,
`nonzero()` and anything whose output SIZE depends on values, printing, a call into C that Dynamo does not know.
What removes them:

- Make shapes independent of values. Rows that are finished are MASKED, not removed; a growing sequence becomes a
  fixed-size buffer with a position; a set of varying size is padded to a fixed size in a tensor. (After padding,
  look at the graph again: a membership test over a padded set decomposed into a sort and a search where one
  broadcast comparison was a single kernel.)
- Compile the step, not the loop, when the loop's control is data-dependent: the loop stays in Python and reads
  ONE number per graph call (how many rows still run), everything else stays on the device. A generation loop
  written with row removal and growing shapes compiled into dozens of frames and recompiled dozens of times; the
  same loop over a fixed-shape cache with masks was four graphs and no break.
- Then cut the reads: the host read is a synchronization. Read once per call, or once per several steps, or
  launch the next step before reading (section 6).

RECOMPILES. Each compiled entry is valid under its guards; a call for which no entry's guards hold compiles
again, up to `torch._dynamo.config.recompile_limit` (8 by default) entries per code object, after which the
frame runs UNCOMPILED from then on, silently but for one warning. Causes: another shape or dtype; a Python
number argument (specialized by value); an attribute of a module or config object that changed; an object that
was replaced by another; grad mode. What to do about each:

- Few shapes: `dynamic=False` and one static graph per shape. Static graphs are also what Inductor optimizes
  best (it did not use channels-last for symbolic sizes; graph passes that match shapes need them static).
  Many shapes: `dynamic=True` for that function, possibly beside a static one for the expected shape.
- A batch of ONE is specialized by Dynamo and compiles apart from the dynamic graph. Running it as a batch of two
  (repeat, and drop a row) removed that compile; `expand` did not.
- Raise `recompile_limit` when legitimate edits (an epsilon, a hook) accumulate entries, and give every callable
  you build a code object of its own (`reusable.rearm.own_code` copies the function's code object), so that two
  callables for two caches do not share one entry list: entries are tried in order, and every entry in front of
  yours costs its guards.
- Variants that are compiled lazily compile in traffic. Run every compiled function once at build time on a
  representative input (every shape path, every variant), and keep per-setting state (one slot per cache length,
  per stop-set size) instead of rebuilding it when the setting comes back.
- An entry that matches too easily is as bad as one that fails: after a cache tensor had been replaced by a
  clone, a new entry guarded it by type and shape only, accepted the original as well, sat first in the list and
  shadowed the fast entry for good: right values at eager's speed, no guard failing, nothing to re-arm. After a
  probe, look at speed and at the entry list, not only at values.

## 2. Guards: what they cost, what may be done about them

Guards are the price of following state: for every module, attribute, global and tensor the traced frame read,
a check that it still is what it was. Their time grows with the number of Python objects the frame touched
(a deep module tree: thousands of guard lines, hundreds of microseconds) and is pure host time in front of the
launch. See it with `TORCH_LOGS=guards` (the tree, and "Guard eval latency" once per compile, measured cold) and
by timing `entry.guard_manager.root.check(f_locals)` in a loop (PROF.md).

What was tried, in rising order of risk:

- Fewer objects in the frame. Compile a small function that closes over the model instead of a method of an
  object with much state; copy the per-call input into a tensor you hold, so the function takes no argument.
  And nothing extra around the call: `torch.compile(fn, dynamic=False)` patches Dynamo's configuration around
  EVERY call (its enter and exit hooks); for a function without inputs set
  `torch._dynamo.config.automatic_dynamic_shapes = False` once instead. Small, but in front of every launch.
- `torch._dynamo.mark_static_address(t, guard=True)`: the tensor becomes an attribute of the graph, guarded by
  identity, instead of an input fetched and guarded on every call. In-place updates of it are followed (it is
  read where it is); replacing the object compiles again. Check that the mark is honoured in your tree: for
  `nn.Module` parameters stock Dynamo ignored it.
- `torch._dynamo.config.skip_nnmodule_hook_guards = False`. This one ADDS guards, and you want it: by default a
  forward hook registered after compilation is NOT followed, by the stock configuration either. It cost nothing
  measurable.
- `use_lamba_guard_for_object_aliasing` (the name is spelled so): a small gain in some states, none in
  others. Together with the dict tags below it once made the slow path after `train()`/`eval()` slower still.
- `use_recursive_dict_tags_for_guards` (skip everything below a module while its dict's version tag is
  unchanged), and source changes in Dynamo that widen what counts as unchanged. These gave the largest guard
  savings and passed every announced probe for several climbs. They were then judged UNSOUND by a suite of other
  programs run under the same settings, and every state built on them was withdrawn. Besides, any write to the
  modules' dicts (`model.train()`, `model.eval()`) loses the fast path for good unless something compiles again,
  which showed as a speed check failing after such an event.
- Dropping guards (`guard_filter_fn`, the stance `skip_guard_eval_unsafe`): you promise the state never changes.
  Use them to MEASURE what guards cost, never in a state.

The lesson of those climbs: making guards cheaper is a change of correctness, and the probes you know about do
not cover it. The sound alternative is to leave every guard in place and make its time not matter: launch the
graph first and evaluate the guards while the device works (section 6).

## 3. Choosing what the graph runs

MODES. `torch.compile(fn)` is Inductor without CUDA graphs. `mode="reduce-overhead"` is
`options={"triton.cudagraphs": True}`; `mode` and `options` cannot both be given, so states that need other
options write the options. `mode="max-autotune"` adds tuned templates for products and convolutions: on small
operands they were no better than the vendor library. Any choice made by timing (Inductor's autotuning, an
engine or kernel choice of your own) is noise when it is timed on a shared GPU, and a persistent cache then
keeps the noise: tune with the GPU to yourself, or do not persist.

CUDA GRAPHS are the first and largest step when a call is many small kernels, and close to nothing when it is a
few large ones. What they assume, and how each assumption shows when it is broken:

- Static shapes. Every new shape records a new graph (a warning after 8); a symbolic-shape graph may be skipped.
- Every input is either STATIC (a parameter, a buffer, a tensor marked with `mark_static_address`: used where it
  is, its address checked on every call) or copied into the graph's own memory on every call (a copy kernel per
  input in front of the replay).
- A graph may write an input only if that input is static. A graph that writes any other input runs WITHOUT a
  CUDA graph: right, slow, and it says so ONCE, in a warning at its first call ("skipping cudagraphs due to
  mutated inputs (N instances)", with the user's line that writes). No `TORCH_LOGS` is needed for it, but a
  log nobody reads hides it: assert `torch._dynamo.utils.counters["inductor"]["cudagraph_skips"] == 0` after
  the warm-up. So state written in place (a cache, a position, running statistics) must be marked, and stays
  marked only as long as it is the same tensor object.
- No tensor on the CPU inside the graph, no operator outside the supported set (the same warning and counter:
  "skipping cudagraphs due to cpu device", "disabling cudagraphs due to incompatible op").
- The outputs live in the graph's memory and the NEXT replay overwrites them. Inductor's CUDA graph trees track
  which outputs are alive, but a result a caller keeps across calls is still yours to make safe: clone on the
  way out (a copy kernel behind the graph, a few percent where the outputs are large). Test both ways a caller
  keeps a result: as a tensor, and through DLPack.
- Several compiled graphs in one call are nodes of one tree, and a graph must not read an output of an earlier
  replay that a later one has overwritten ("accessing tensor output of CUDAGraphs that has been overwritten by a
  subsequent run"). Two functions compiled apart and called in turn hit this; the cures are a clone,
  `torch.compiler.cudagraph_mark_step_begin()`, or one graph of its own per compiled function (section 5).
- Warm-up: the first call of a compiled graph runs plainly, the second records, the third is the first replay.
  Three calls per graph and per shape before a number means anything.
- A model that stores a graph output on itself in `forward` (`self.grid = ...`) keeps that output alive for
  ever, which pins the graph's memory and disables anything that needs "the last outputs are dead".

STATIC INPUTS. The per-call input can be made static too: hold a tensor of your own, mark it, copy the call's
input into it (`held.copy_(x)`), and compile a function that takes nothing. Then nothing the graph reads can
move. Inputs of another shape, dtype or device go through a second, ordinary compiled function; write that
branch at once, the checks ask for it.

WHAT STAYS THE MODEL'S. Results are judged against eager in the model's own precision: do not change dtype,
do not fold what eager would follow. Normalization statistics folded into a convolution must be recomputed in the
graph on every call from the live tensors (one small kernel) so that an updated statistic is followed; freezing
them is a wrong result waiting for the probe. Layout is yours to choose: channels-last was converted per
convolution module (the whole-model conversion raised on a five-dimensional buffer) and removed a layout copy of
the weights on every call.

INDUCTOR OPTIONS that were tried: `cpp_wrapper` (helps a host-bound graph that cannot use CUDA graphs, such as a
dynamic-shape one, and still left most of its host time); `realize_reads_threshold: 0` together with moving a
mask in front of an `expand` (a pointwise value read by N extern operators was recomputed N times; either change
alone did nothing, both made the N launches one); `combo_kernels`, `aggressive_fusion`,
`realize_opcount_threshold`: inside the noise; `triton.cudagraph_trees_generation_cloning="user_visible"`: wrong
through DLPack (section 8).

## 4. Measuring where the time is

TWO NUMBERS, always both. SYNCHRONIZED: `torch.cuda.synchronize()` after every call; in a stock call, where
nearly all of the host's work is in front of the launch, this is host and device in series. BACK TO BACK: no
wait inside a block of calls, results kept until the block's end; this is the larger of host per call and
device per call. Their difference is the host time in front of the launch, during which the device has nothing
to do (and the few microseconds a synchronization costs). A change in front of the launch moves the first
number and not the second; a faster kernel moves both. To know what bounds the back-to-back number, compare it
with the device alone (the graph replayed by itself, or the sum of the kernel list): about equal, the device is
the bound and only kernel work helps; well above it, the host cannot keep up and no kernel work will help.

WHAT MAKES A TIMING HONEST

- Alone on the GPU. A timing taken beside another job read up to twice the true time, and three wrong
  explanations of one defect were built on such timings. On a shared GPU compare only within one job, in the
  order A, B, A.
- Warm: compiled, recorded, replayed, every lazily made thing made (section 3). And like with like: a process that
  compiled afresh ran a tenth slower than one that loaded the compile cache (its guard time was twice the
  other's; a differently scattered heap was presumed, not shown), so compare two cached processes or two fresh
  ones.
- Process to process the host time itself differs by a tenth; the harness's median of several processes is the
  number, a single process of yours is an estimate.
- The recorded-graph effect: a process that replays recorded CUDA graphs runs the gaps between a replay's
  kernels a few percent slow from its last recording until a CUDA context is next CREATED on the device by any
  process. The harness makes and releases an idle context before every timed block; a timed job of your own does
  not get one unless it makes one (PROF.md's script does, and prints the call before and after), and may read
  that much slower than the harness.
- CPUs over quota. A harness on throttled cores overstated a host saving five times. The ranking of two variants
  survived; the size did not.

HOST TIME BEFORE THE LAUNCH. Time the pieces, each in a loop of its own, in a job that has the GPU alone: the
guards (`root.check`), the entry lookup, each check of the replay path, each input copy, the launch call itself;
then the graph alone (replay and synchronize; replay back to back); then the whole call. The pieces must add up
to the whole; when they do not, the missing part is real and has a cause (a hash of a code object that walked
its bytecode on every call hid there). A piece timed alone is warmer than the same piece inside the call: a loop
that took a quarter of its in-call time alone was all cache misses in the call.

DEVICE TIME. Two tools with different uses:

- `torch.profiler` with the CUDA activity gives the LIST: which kernels a call runs, how many launches, their
  relative weight. That list is how silent non-matches are found (a layer still running three kernels where the
  pass should have left one). Do not take times between kernels from it: the profiler's own cost sits on
  `cudaGraphLaunch`, it showed a gap between the input copy and the first kernel that did not exist without it,
  and its kernel sum differed from the graph's real time. A hundred minutes and one reverted compiler change
  went into that gap. A process also stays a little slower after a profile: profile last, time first.
- A microbenchmark gives the TIME of one operator: N launches of it captured into one CUDA graph, each launch on
  operands of its own (as many distinct weights as the model has layers), replayed and synchronized, alone on
  the GPU. The three ways this goes wrong: timing the launches from Python (that measures the host: tens of
  microseconds for a kernel of a few); one repeated operand (warm caches flatter every memory-bound kernel);
  a cut-down kernel ("loads only") whose loads the compiler then removes or narrows, so that nothing was tested.

DO NOT DIAGNOSE BY ARITHMETIC. "The kernels sum to X and the step takes Y, so Y - X is launch gaps" was wrong:
the direct test (the same graph with 0, 1, 2, 4, 8 extra empty kernels) showed a launch costs a microsecond or
two, and the change built on the diagnosis gained nothing. Test the cause directly before building on it.

A COST MODEL for anything with a fixed part: time of a call = F + n * b (F: prompt pass, set-up, overshoot;
b: one step). It predicted to a percent the ratio at which a speed check on shorter calls failed; a faster step
makes that ratio WORSE, so cut F first.

## 5. Changing what the graph runs

WHERE. Inductor takes passes over the FX graph: `options={"pre_grad_custom_pass": ...}` (torch-level operators,
before AOTAutograd), `"post_grad_custom_pre_pass"` and `"post_grad_custom_post_pass"` (ATen operators after
decomposition and functionalization, before and after Inductor's own post-grad passes). A pass is a
`torch._inductor.custom_graph_pass.CustomGraphPass` with `__call__(graph)` and `uuid()`; the uuid is the pass's
key in the compile cache and must change when the pass or its arguments change (a hash of its source file
through `torch._inductor.custom_graph_pass.get_hash_for_files`, plus the arguments). Read the graph you are given
before you write a matcher (`TORCH_LOGS=post_grad_graphs`, or print it in a pass): after functionalization an in-place
write of an input is a functional operator plus a `copy_` back to the placeholder at the end, a half-precision
normalization has float32 statistics and casts in the middle, a `repeat` is a real copy.

RULES FOR A PASS (each one was a wrong result or a lost day)

- Match narrowly: dtype, static shape, device, and the USERS of every value you remove. A value with another
  reader is not yours; a placeholder you fold a write into must have no other reader or writer you have not
  seen. Refuse everything else, and keep a list of what was refused and why.
- Erase only the nodes you replaced. `graph.eliminate_dead_code()` in a pre-grad pass deleted the in-place
  writes of a cache: nobody "uses" their results.
- Give the new node the old node's `meta` (`new.meta.update(old.meta)`). A node without it is invisible to the
  next pass's matcher and to Inductor's shape logic: twice a pass "matched nothing" because of that.
- Count the sites each pass rewrote and compare with the count you expect for this model; assert it in your
  test. Re-count after any change upstream (a guard setting changed which tensors were inputs and with that the
  graph the passes saw).
- Test the pass on the CPU with a small model through the operators' reference paths, then in the deployed dtype
  on the device: the CPU test passed where the device run asserted on a float32 that only the half-precision
  graph contains.

CUSTOM OPERATORS. `torch.library.custom_op("mine::name", mutates_args=(...))` with a Python body that first asks
"does my kernel cover this call?" (device, dtype, sizes, alignment, contiguity) and otherwise runs a reference
written in plain PyTorch. The reference is three things at once: the fallback that keeps every other program
right (the CPU, another dtype, a size the kernel does not have), the oracle of the unit test, and the
documentation. What to know:

- Declare every mutation. Inductor schedules by what an operator reads and writes; an undeclared write, or a
  write folded into another launch, can be ordered after a reader of the old value. Folding a counter's `+= 1`
  into a later launch was right only where every reader was known to come before it; read the generated code
  (`TORCH_LOGS=output_code`) to see the order.
- Under a CUDA graph the Python body runs ONCE, at the recording. Whatever it decides then is frozen into the
  graph: the cover test, pointers, scalar arguments. Everything that varies per call must be read by the kernel
  from device memory. Buffers made there are made with `torch.empty`: a `zeros` or `full` is a kernel of the
  graph on every replay.
- A launch that the device refuses ("too many resources requested for launch": registers times threads, shared
  memory) must fall back, remembered per variant; test every kernel at the bounds of what its cover test claims.
- The key under which a compiled kernel is cached must contain everything that changes the binary. Two variants
  under one key were one binary (a comparison of nothing); a development kernel under the tree kernel's key was
  an illegal memory access.
- A "poison contract" proves that skipped work is not used: the reference writes NaN where the kernel computes
  nothing, and the test asserts no NaN reaches a result. Then make sure the poison never reaches PERSISTENT
  state: NaN rows written into a cache made the first call right and every later one wrong.

WHAT PAYS IN A KERNEL OF YOUR OWN. Vendor libraries are hard to beat at the operator they were written for: a
plain product kernel lost to the BLAS at full batch, a fused convolution lost to the library's best plan on
most shapes. What won was doing LESS or doing TWO THINGS in one launch:

- several operators that read the same operand in one launch (the operand is read once);
- reading data where it is instead of copying it first (a repeated tensor, a layout copy, a padded input);
- not computing what is not needed (rows that are finished, logits when only the argmax is used);
- one kernel for many tiny ones (all normalization folds of a model, all per-layer counters, a step's
  bookkeeping);
- folding the cheap neighbour into the expensive kernel (bias, residual, the following normalization, the
  argmax) so that its launch disappears: a launch costs about what a small kernel costs.

A kernel is admitted the way the detector's was: only after its result matched the reference on the call's own
input, and only where its time, measured as a graph replay, beats the library's. Changing the order of rounding
(a normalization applied after the product instead of before) is not bit-equal to eager and moves a few
borderline results; judge it by the task's announced accuracy check over all of its data, and keep the exact
state recorded as the fallback.

NVRTC (`torch.cuda._compile_kernel(source, name)` in this build) compiles in a fraction of a second and needs no
tuning run; Triton through Inductor fits when the kernel is pointwise or a reduction. Vendor operation graphs
(a convolution with its affine and activation as one cuDNN backend graph) exist per shape and precision: each
needs its fallback, a cap on the workspace (one plan asked for more memory than the device has), and a choice
by measurement per shape.

MOVING HOST WORK INTO THE GRAPH. In a loop, the Python between two graph calls is host time per step: the
bookkeeping of a step became one operator, the stop test one comparison, the result one number read per call;
two steps per graph call halved the host time per step once the host was the bound.

A CUDA GRAPH POLICY OF YOUR OWN. `torch._inductor.config.cudagraph_policy` (an object, not a string: set it on
the config, `torch.compile`'s options refuse it) decides how a compiled graph is recorded and replayed.
Inductor's trees serve every program: several graphs per call, outputs alive across graphs, inputs that move;
for that, every call walks the tree and checks liveness. A step that is ONE graph whose inputs stay where they
are needs none of it. `reusable.lean_cudagraph` is one such policy: per compiled function one graph per set of
static-input addresses; a call checks the addresses, copies the other inputs, replays. Its conditions are the
general ones:

- everything the trees do that you drop needs a way back to the trees: a backward graph, a written input that
  is not static, an input that is not a tensor, a call from another thread, an output of the last replay still
  alive, more address sets than you keep;
- record under exactly what the trees record under (their `_record`: the RNG state preserved, the device, the
  cuBLAS handles cleared, the capture's dispatch mode); a recording made under `torch.cuda.graph` alone was
  found wrong by reading, before it ran;
- the address check is host time in front of the launch: PyTorch's own function for it costs tens of
  nanoseconds per tensor in bindings; a compiled loop over the storages costs a few percent of that. If you
  read raw memory, verify the layout at run time on every storage and keep PyTorch's function as the fallback.

PROCESS SETTINGS that change no result: `madvise` huge pages for the heap once the callable is warm
(`reusable.huge_pages`) cut the TLB misses of guards and pointer walks by a few percent of the call. Garbage
collection is not in a warm call (frozen, disabled, on: the same).

## 6. Changing when it runs

When every guard must stay and the host time in front of the launch is mostly guards, turn the order around:
launch first, evaluate the guards while the device works, and take the launch back if a guard fails. Not one
guard less is evaluated. It moves the synchronized number (the device no longer waits for the host); back to
back was already hiding the host. `reusable.launch_ahead` with `reusable.undo_log` is one way. What makes it
EXACT is a list, and each line needs its test:

- You know every write of the graph. Inductor tells the policy which inputs are mutated; the graph must draw
  no random numbers (compare the generator's state across the recording).
- Every write can be put back bit for bit. Either the graph writes none of its inputs (then a launch that is
  not used is simply discarded), or the writing kernels store what they overwrite on every launch (the old rows,
  the position) and counters are advanced by amounts that can be subtracted. The undo runs as raw kernels: no
  operator of PyTorch touches the caller's tensors.
- The memory the launch reads and writes is alive and where it was: the recording holds the storages itself
  (aliases made at the recording) and checks before launching that none was resized. Whether the CALLER's
  tensors are still those is asked later, by the graph call's own address check; if not, the launch is taken
  back there.
- No output of the previous replay is alive (the launch would overwrite a result the caller holds).
- It is an ordinary call: `torch.compile`'s default stance, no Dynamo callback active (not inside another
  compiled region or a trace), no export, the thread that recorded.
- The entry that will run is the entry that was armed: read Dynamo's entry list after the launch; the first
  entry must be the same code object with the same guard manager, its guards are evaluated by that manager on
  the locals Dynamo would pass, and its code is then run as Dynamo would run it. Arm only after one watched call
  in the ORDINARY order showed that this entry's code is served by exactly one replay of exactly that recording.
- Anything else (another entry in front, a guard that fails, an exception) takes the launch back in a `finally`
  and goes the ordinary way; after any take-back the next call is watched again.

Test it by forcing each line to fail: edit an attribute so that a guard fails and compare the caller's state
before the call with the state seen when the ordinary path starts (bit for bit); point a tensor's `.data`
elsewhere while armed; call under `set_stance("force_eager")`, from another thread, with a result still held.

The same idea in a loop: launch the NEXT graph call before the count of the running one is read. It is exact
when a call launched after the last row finished produces masked steps only. And for a pure graph (a prompt
pass): replay it before the compiled function is called and use the result only if the call arrives at the same
recording with the same inputs.

Traps: hashing a code object walks its bytecode (key dictionaries by `id(code)` and keep the object beside it);
a launch-ahead that never fires (count launched and taken back; something kept the last outputs alive).

## 7. The checks a state must pass before it counts

Run them in this order; each catches what the one before cannot.

1. The unit of the change: operator against its reference (bitwise where it claims to be exact, within rounding
   where it does not, every fallback path), pass against the eager model on the CPU.
2. In the model on the device, in the deployed dtype, against eager on the task's own inputs, over SEVERAL
   consecutive calls (state carried from call to call is where the first call is right and the second wrong).
3. Everything eager follows between two calls must be followed. The list that the checks of this experiment
   and my own probes grew to; go through all of it, not the announced part only:
   - a weight updated in place; written through `.data`; `.data` pointed to another tensor; the parameter
     replaced by a new one; a buffer or running statistic updated;
   - a Python attribute edited (an epsilon, a scaling, a slope, a setting of a configuration object);
   - `model.train()` and back to `model.eval()`; dropout made active; a forward hook registered after the warm-up,
     and removed;
   - another batch size (including one), another input size or prompt length, another dtype or device of the
     input, and the timed shape again afterwards;
   - the task's state put back or reset (a cache, a position), a caller that writes the input tensor in place
     between calls, a state tensor replaced by a clone;
   - a second callable built for another model or cache, used in turn with the first;
   - a call from another thread; a call under `torch.compiler.set_stance("force_eager")`.
4. Results kept across later calls: as tensors and through DLPack; a result the caller overwrites.
5. SPEED after each such event, not only values (the checks here ask for nine tenths of the speed before): on
   the timed shape, after another shape, a second callable, a weight update, train/eval. Look at your fallback
   counters there: a permanent silent fallback is "right" for every value check.
6. The task's accuracy measure on all of its data against eager's (and against a wider precision where eager's
   own rounding error is the yardstick).
7. Other programs: every global setting of `torch._dynamo.config` / `torch._inductor.config` and every change
   in the compiler's source acts on every program compiled in the process. In this experiment a suite of small
   programs is run under your settings and your tree; a setting that is right for your model and wrong for one
   of them fails the state. Prefer mechanisms that act only on graphs they recognize and check themselves.
8. After a change in the compiler's source: its own tests, with a baseline taken on the unchanged tree first
   (some failures are the build's).

All of it on exactly the state that is recorded: no edit between the verification and the hand-in, none while a
measurement that reads the live tree is running.

## 8. Mistakes that produced wrong results or failed checks

- A mask that WAS the state tensor, written in place before it was used; an integer that aliased a layer's
  counter. Snapshot state before in-place updates; never alias what another operator advances.
- Dead-code elimination over in-place writes; a pass inserting nodes in front of a node it then erased.
- A mutation folded into a launch and scheduled after a reader of the old value.
- NaN from a reference path written into persistent state.
- A kernel run under a stale cache key; a kernel whose launch was refused at the size its cover test admitted.
- A node without `meta`, so the next pass skipped the site silently (found only in the kernel list).
- Half-precision graphs that contain float32 in the middle: the operator returned the wrong dtype on the device
  while the CPU test passed.
- Outputs "cloned" by swapping the storage's data pointer: tensors kept by the caller were right, the same
  results kept through DLPack were overwritten (the capsule holds the old pointer). Outputs must be the caller's
  own memory before anything can export them.
- A recording made without the trees' recording contexts.
- Hooks registered after compilation not followed (the default; section 2).
- Guard savings that passed every probe and failed other programs (section 2).
- A speed check failed after `train()`/`eval()` because a guard fast path was lost and extra guards then ran on
  the slow path; another failed on short calls because the fixed cost weighed more after the step got faster.
- A helper that called an API this tree does not have: the official measurement failed in every process,
  "measured before verified".
- My own probes: a reference computed from a state the probe had already edited; a threshold stricter than
  eager's own rounding. A probe that reads BAD is first checked against eager run twice.

## 9. What did not pay, and why

- A plain kernel against the vendor library on the library's own operator at full size: slower. It paid only
  with fusion or skipped work.
- Prefetching the next kernel's weights, inside the kernel or on a second stream: the memory rate is the bound;
  the launch grew by what the product saved.
- More fusion past the point where the kernel needs more registers or shared memory (fewer blocks per
  multiprocessor): exact fused normalization chains, cross-block waits (a wait costs what a launch costs),
  argmax plus bookkeeping in one kernel.
- More graph variants (a third graph, tiers by live rows): nothing or a percent lost; each variant is also a
  compile to prime and a path to check.
- Kernel geometry tweaks inside the noise; rounding block counts to powers of two cost a fifth at small sizes.
- Exhaustive search of a library's engine knobs: the heuristic's choice or a short list was as good; chunking a
  batch for cache locality when the layer is kernel-bound; a space-to-depth rewrite of a first layer (exact,
  slower).
- Host-side: `gc.freeze()`/`gc.disable()`, `skip_guards_on_constant_func_defaults`, a raw memcpy call for one
  small input, a two-part capture, holding aliases so that a pointer check touches fewer cache lines (the cost
  was the bindings, not the misses). Each inside the noise.
- Inductor's combo kernels, aggressive fusion, realize thresholds on their own (section 3).
- A leaner replay path while the step was long. It paid later (section 0, last rule).

## 10. What is not covered, and an order of work

Not covered by experience: a training step (the published states are the stock configuration: a backward graph
goes to Inductor's own CUDA graph trees in `reusable.lean_cudagraph`, and nothing here was tried on an
optimizer step), several GPUs, sampling with random numbers inside the graph (a graph that draws random numbers
is excluded from launch-ahead), `max-autotune` beyond one look.

An order that fits a short climb:

1. Read the start state's own map and re-measure it unchanged. Take its two numbers and its kernel list.
2. One graph per call? Entries, breaks, recompiles, first-call times of every setting the checks use. Fix these
   first: nothing below is stable until then.
3. Host-bound or device-bound (section 4)? Work on the larger share only.
4. Host: fewer objects in the frame, static inputs, a replay path without what the model does not need, then
   the order (launch ahead). Leave the guards themselves alone.
5. Device: the kernel list, largest row first: remove launches (fuse, skip, read in place) before you try to
   make one kernel faster.
6. After every kept change: unit test, in-model test, the task's checks, the speed check, the other-programs
   check; then record. Stop changing things with enough time left to run all of them on the final state.
