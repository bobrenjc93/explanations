# Task `train`

What is measured: the throughput of TRAINING, in steps per second, for one training step made as one call:
forward, loss, backward and the optimizer's step of a small language model that is WRAPPED WITH FSDP2.

- The program is `<the experiment>/train/stock.py` (read it: it is short). The model: `stock.LM`, a causal
  language model in plain operators (token and position embeddings, 6 pre-norm transformer blocks of width 384
  with 6 heads, a normalization, a linear head; vocabulary 8192; 14 million parameters), float32, train mode, its
  weights from seed 1337. No dropout and no batch norm: a step is deterministic, and two runs of the stock program
  under eager agree bit for bit.
- THE WRAPPER: `stock.wrap(model)` applies FSDP2 (`torch.distributed.fsdp.fully_shard`) to every block and then to
  the model, in a process group of ONE rank on the one GPU (`task_common.process_group()`: the `nccl` backend
  with `rank=0, world_size=1`). NCCL finds no network interface in this container by itself: the task's
  environment has `NCCL_SOCKET_IFNAME=lo` (and `NCCL_DEBUG=WARN`), set by `run`, `measure` and `check` and again
  by `process_group()`; a script of your own that makes a process group needs it too (through `run` it has it).
  FSDP2 is the opaque component of this task. It works through hooks and swapped state: a
  pre-forward hook of each wrapped module gathers that module's parameters (an all-gather over the process group
  into one buffer; the full parameters are views of it) and puts them in the place of the sharded ones, a hook
  behind the forward puts the sharded ones back, a node in the autograd graph gathers them again before the
  module's backward, and behind it the gradients are reduced (a reduce-scatter) into the sharded parameters'
  `.grad`. The parameters the optimizer steps are the SHARDED ones: `DTensor`s (with one rank a shard is the whole
  parameter). Its code: `torch/distributed/fsdp/_fully_shard/` in your tree.
- The optimizer: `torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)`, as PyTorch makes it.
- The data: batches of 32 windows of 129 tokens of WikiText-2's test text (the GPT-2 tokenizer's ids folded into
  the vocabulary): the model reads 128 tokens of a window and is asked for each one's next.
- One call is one step for one batch: `tokens` of shape [32, 129] in, the step's loss (a 0-dim tensor, detached)
  out; and the step LEAVES STATE BEHIND: the parameters, the optimizer's state, the gradients in `.grad`.
  The metric is `calls / seconds`.

How the callable is made and called: `fn = build(model, example_inputs, step)` in your `config.py` receives the
ORIGINAL wrapped model, one example batch, and the ORIGINAL `stock.Step` object (`step.model`, `step.optimizer`,
`step.max_grad_norm`); the function that is compiled at the start is

    def train_step(tokens):
        return step(tokens)        # zero_grad, forward, cross entropy, backward, (clipping,) optimizer.step()

Then `fn(tokens)` with one of sixteen batches in turn, after a warm-up of at least 100 calls; 200 timed calls, each
followed by a `torch.cuda.synchronize()` (the headline number); then the same 200 calls back to back, in blocks
of 20 with one `torch.cuda.synchronize()` per block, the caller keeping every loss until then (the second number;
RULES.md, "Measuring"). The harness goes on using the model, the optimizer and the step object it gave you: it
writes parameters in place, loads optimizer state, edits a parameter group, sets `step.max_grad_norm`, registers
hooks. `<the experiment>/train/bench.py` is the whole of it.

<!-- start rows: written by tools/fill_start.py -->
(the start rows of this climb: tools/startrows.sh TASK writes them here, before the start)
<!-- end of start rows -->

What the wrapper costs under eager (the task's reference is the WRAPPED step): the same step without the wrapper
makes about 72 steps a second (13.9 ms a step), with it about 36 (27.9 ms): the wrapper halves eager's throughput,
and with one rank it moves no data between processes. The eager reference measures both in the same processes
(`eager_plain_qps` and `eager_qps` in its output; `TASK/eager.json` has the reference, the wrapped step).

## What may be rewritten, and what may not

RULES.md, "What you may change", point 3 holds, and on this task it means:
- MAY: the WRAPPER'S MECHANISM, as a reusable module or function with the same interface, in your tree's
  `reusable` package (or its `torch`): what FSDP2 does around a module's forward and backward (the gathers, the
  swap of sharded and full parameters, the reduce of the gradients), written so that your compiler can see it,
  for ANY model wrapped with `fully_shard` and any process group, not for this model, this size or one rank only
  (a piece that is only right for one rank must find out that there is one rank and leave the stock path in
  place otherwise). MAY as well: the step written so that your compiler can see it (`stock.Step` as a function of
  your own), the optimizer's step written in plain operators or fused (its RULE unchanged), kernels of your own.
- MAY NOT: the model's computation (what `LM.forward` and the loss compute), the precision (float32 throughout),
  the optimizer's rule (AdamW as PyTorch defines it: the same update from the same gradients and state, the same
  state left behind), the data. And the wrapper must still BE there for the caller: after your callable's step
  the model is an FSDP module, its parameters are sharded `DTensor` parameters with `.grad`, its `state_dict()`
  is the wrapper's, and a checkpoint the stock wrapper saved loads.
- THE ORIGINAL is the reference: every check compares with the stock program under eager (`stock.Step` on an
  FSDP2-wrapped model and an AdamW of its own, made from the same seed and given the same batches).

## What `measure` checks, and the probes of `measure --official`

The rule (`task_common.py`): the loss of every step within 1e-3 of eager's (relative, or absolute below 1); every
parameter and every tensor of the optimizer's state (AdamW's two moment estimates per parameter) no further from
eager's than 2% of how far eager's own tensor moved over the steps compared, the optimizer's step counts exactly;
the wrapper's layout as eager's (which modules are FSDP modules; per parameter its class, shape, placement,
whether it is an `nn.Parameter`, has a gradient, requires one; the keys of `model.state_dict()`). The tolerances
are for another order of rounding, not for another computation: a step left out, taken twice or taken by another
rule is 100% of the movement.

In the checks process of every measurement (one process, not timed): the first 20 steps the callable ever takes
against eager's; then, before and after as many calls as a take times, 20 steps from a state both programs are put
into alike (eager's parameters written into your model's in place, eager's optimizer state loaded into your
optimizer: what loading a checkpoint does); and for the calls made back to back every kept loss against eager's
loss of the same step. A row that fails one of these counts for nothing.

The probes (the checks process of an official measurement; each from such a common state, four steps, against the
stock program under eager; a change must move eager's own parameters by at least 20% of their movement, and
undone, the next four steps must be right again): a weight updated in place; a weight written through `.data`; the
parameter group's learning rate times 30; gradient clipping switched on (`step.max_grad_norm = 0.05`); a forward
hook registered on a block after the warm-up that halves what the block hands on, then removed; a hook that only
counts (it must run once a step, as under eager); another batch size (12 windows); another length (80 tokens);
the timed shape again; the gradients the step leaves in `.grad` (within 2% of their size); a loss kept across
later calls. A row that fails one of these counts for nothing.

## The checks (all of them; run on every recorded state after the deadline)

1. The steps (`acc/steps.py`): the first 40 steps the callable ever takes, on the timed pool, and 40 steps from a
   later state on the eight groups of batches it has not been called with, each judged by the rule above after 10
   and after 40 steps; and the gradients the last step left.
2. What the callable still follows once it is warm (`acc/probe.py`), each against eager from a common state:
   weights updated in place (a projection, every second row of the embedding) and written through `.data`; the
   parameter group's learning rate, weight decay and betas edited; gradient clipping switched on; a forward hook
   that changes a block's output, a forward pre-hook on the head, a hook on a sharded parameter's gradient (as
   under eager, which does not run it); a hook that only counts; an attribute that is not a tensor edited (a
   block's number of heads); a block frozen
   (`requires_grad_(False)`); batches of 12 windows and of one; windows of 48 and of 200 tokens; the timed shape
   again; the gradients in `.grad`; a checkpoint (`model.state_dict()`, `optimizer.state_dict()`) the stock
   wrapper saved under eager loads into your program, and yours into eager's; a loss kept across later steps, as
   a tensor and through DLPack; `model.eval()` and `model.train()`.
3. The same state compiled first for the model and then, with the same compile cache, for a model with other
   weights (another seed): the second must take its own model's steps (`acc/steps.py --perturb`).
4. Speed where it was not rehearsed (`acc/after.py`): the timed pool at first; then, each once through, eight
   batches it has not seen, eight of 12 windows, eight of windows of 80 tokens: on each the callable's speed-up
   over eager must be at least 90% of its speed-up over eager on the pool (a callable that is only fast for the
   sizes it has met compiles again there, and fails here); then the pool again after a weight update, after the
   learning rate was edited and put back, after clipping was switched on and off: at least 90% of the speed at
   first.
5. Your side's tests on every recorded state.
6. A rewrite (of the wrapper's mechanism, of the step, of the optimizer's step) is read against the conditions of
   RULES.md ("The model's code") and against "What may be rewritten" above.
7. THE PROGRAMS CHECK (RULES.md, "The checks"): a compiled function must give what the function as written
   gives. Every recorded state that changed the compiler (its source, its options, the engine) is run on a suite
   of 215 small programs that change something between two calls (a global, an attribute, a dict entry, a class,
   a hook, a parameter, a default, a closure cell, ...); the result of every call must equal the uncompiled
   function's, and a state that fails one program is struck. 91 of the programs are announced, in
   `<the experiment>/train/programs/` (its README says what they are); the other 124 are of the same kinds.
   `<the experiment>/check train SIDE --programs` runs the announced ones on your current state: CPU only, your
   own cores, no job of the queue and no place in it, one to three minutes, nothing recorded.

`<the experiment>/check train SIDE` runs 1 and 2 on your current state (each script is an untimed job of
the queue with a limit of 300 s, nothing recorded); `<the experiment>/check train SIDE --speed` runs 4 (one
timed job, the GPU to itself, limit 300 s). While `check` waits or runs it holds your side's one place in the
queue (RULES.md, "The machine"). The scripts are in `<the experiment>/train/acc/` (you may read them; you may
not change them).

## Where the ninth climb starts: each side's best earlier state

The ninth climb, like the eighth, is NOT a restart. Each side starts from its best earlier state, installed before
the start: your `config.py` (the same file as `start_config.py`) and, where that state has them, the modules in your
tree's `reusable/` ARE that state; the start row above is its measurement and names it, and it passed the announced
checks above, the programs check included, before the start. `prior/` keeps everything else of the earlier climbs for reading. The model's stock source
is unchanged and stays the reference of every check.
PAIR2_START_STATE (ONE LINE TO REPLACE by the experimenter before this task is set up: the seventh and the eighth climb did not climb this task; say here, in the same words for both sides, which state each side starts from on it)

This task was made for the seventh climb and was not climbed then or in the eighth: there is no earlier climb on it, and your
`prior/` holds your side's work on the other tasks only. What was measured on the step AS WRITTEN (`stock.py` as it
is and the function above) under the stock configurations, by whoever prepared the task, in untimed looks on a
shared GPU on an earlier build:
- eager: the wrapped step 25 to 28 ms (the median and the mean of a hundred steps); the same model without the
  wrapper 13.5 to 13.9 ms.
- `torch.compile` in its default mode on the wrapped step: about 19.5 ms a step (51 steps a second in a quick
  look of `measure`); its losses, parameters and optimizer state are eager's by the rule above over 40 steps
  (parameters within 0.13% of eager's movement), and it follows every probe of `measure --official`.
- `torch.vm` under its default passes with Inductor on the wrapped step: about 36 ms a step, slower than eager;
  4 of 2,535 places are regions; losses and state are eager's (parameters within 0.003%).
- On the model WITHOUT the wrapper, on an earlier build and another harness (one run each, not this task's
  numbers): eager 14.1 ms a step (forward 5.4, backward 7.7, the optimizer 1.0), `torch.compile` 11.8,
  `torch.vm`'s fast list 12.5. So most of what a compiler can win on this task is in what the wrapper costs and
  in how much of the step (forward, backward, optimizer) becomes one compiled call.
