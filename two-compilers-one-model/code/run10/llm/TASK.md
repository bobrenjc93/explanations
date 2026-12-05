# Task `llm`

What is measured: the throughput of decoding with a small language model, in tokens per second, for one decode
step with a static key-value cache.

- The model: Qwen/Qwen3-0.6B (28 layers, hidden size 1024) with its pretrained weights, from the local copy
  `/home/dev/local/suite/dl/qwen3-0.6b` (safetensors), bfloat16, eval mode, `torch.no_grad()`, one H100. Its code:
  `/home/dev/local/d/transformers/src/transformers/models/qwen3/modeling_qwen3.py` and, for the cache,
  `/home/dev/local/d/transformers/src/transformers/cache_utils.py` (`StaticCache`, `StaticLayer`); read only.
- The cache: `transformers.StaticCache(config=model.config, max_cache_len=128)` for a batch of 8: per layer the
  keys and values are tensors of the fixed size [8, heads, 128, head_dim], written in place with `index_copy_` at
  the cache's own position, a 0-dim tensor it advances in place; the attention mask spans the 128 slots. So every
  step has the same shapes whatever the position, and what a step does besides returning logits is writes to
  tensors from outside (the cache).
- The prompts: 8 windows of WikiText-2's test text. The first 64 tokens of each (the prompt length) are put into
  the cache by one eager forward before the callable is built or called.
- One call is one step for the whole batch: `input_ids` of shape [8, 1] (one new token per sequence) in, the
  next-token logits [8, vocabulary] out. A call is 8 tokens; the metric is `8 * calls / seconds`.
- New tokens: each call decodes at the next position. Before every call the harness (not the timed function) puts
  the cache's position back to 64 once 63 new tokens have been decoded (one `fill_` per layer every 63 calls).
- Greedy or sampled: the timed call returns logits and chooses nothing. The checks decode greedily (the most
  likely token), feeding the callable and eager the same token at every step.

How the callable is made and called: `fn = build(model, example_inputs, cache)` in your `config.py` receives the
ORIGINAL model, one example `input_ids`, and the cache the callable is to use (it holds the prompt already); the
function that is compiled at the start is

    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

Then `fn(input_ids)` under `torch.no_grad()`, with one of four inputs, after a warm-up of at least 300 calls;
400 timed calls, each followed by a `torch.cuda.synchronize()` (the headline number); then, from a freshly filled
cache, the same 400 calls back to back, in blocks of 40 with one `torch.cuda.synchronize()` per block, the caller
keeping every result until then (the second number; RULES.md, "Measuring"). The harness goes on using the cache
object it gave you: it empties and refills it through the original model in eager mode, and puts its position back.
`build` may be called again in the same process for a cache of another batch size.
`/home/dev/local/hill10/llm/bench.py` is the whole of it.

<!-- start rows: written by tools/fill_start.py -->
Where each side starts (official measurements on this machine, taken before the start; tokens/s with a
synchronization after every call / without one):
- eager: about 238 / 239 (237 to 242 in the three processes of the task's eager reference, taken once: every row of this task carries it).
- `torch.compile`: 8,299 / 8,596: its start state (`start_config.py`, which is your `config.py` at the start, with the modules in
  your tree's `reusable/`): the ninth climb's final state as it was written again on this machine from its published configuration and journal (config.py and the modules of reusable/; the compiler's source unchanged). It passed the announced checks and the programs check before this row was taken.
- `torch.vm`: 8,218 / 8,928: its start state (`start_config.py`, which is your `config.py` at the start): the ninth climb's final configuration as it was published (the decode-step recipe of the package's library at its defaults, and the heap in transparent huge pages), on this machine's tree. It passed the announced checks and the programs check before this row was taken.
<!-- end of start rows -->

## What `measure` checks in every process, and the probes of `measure --official`

In every process, before and after the timing: a greedy decode of 63 new tokens for the 8 prompts through the
callable, eager bfloat16 and eager float32, each fed eager's previous token. At every step the callable's logits
must be eager's within the dashboard's rule for half precision (equal within 1e-4, or no further from float32
than 10 times what eager is), and its most likely tokens must be eager's as often as needed: at least
max(0.9, 1 - 2 * (1 - how often eager bfloat16's token is float32's)); in practice about 94%. (Token ids exactly
equal to eager's cannot be asked of code that rounds in another order: eager bfloat16 itself differs from float32
on about 3% of the tokens. The number of equal tokens is recorded in every row.)

Also in every process, for the calls made back to back (40 not timed, 400 timed; the caller keeps every result as
handed out and reads it after the last block): the same 440 calls are made once more from the same state of the
cache with a synchronization after each, and every kept result must be the result of its own call (equal within
1e-4, or no further apart than 2% of the logits' size); and the greedy decode above is done once more with the
callable's 63 calls back to back, fed eager's tokens, its results kept and read after the last call, and judged
by the same rule. A row that fails one of these counts for nothing.

The probes (the last process of an official measurement; each against the original model under eager): a weight
updated in place (the last normalization's weight); a weight written through `.data` (a projection in the middle);
another prompt length (40); another number of new tokens before the cache is put back (17, then 30); a result kept
across later calls; `model.train()` and `model.eval()`; another batch size (a second callable built for a cache of
batch 4, in the same process); the timed shape again. A row that fails one of these counts for nothing.

## The checks (all of them; run on every recorded state after the deadline)

1. On all four groups of prompts (32 windows of real text): the greedy decode above, and teacher-forced decoding
   of the text itself: the perplexity of the 63 predicted tokens per window within 2% of eager's, the most likely
   token eager's as often as needed.
2. What the callable still follows once it is warm, each against eager: weights updated in place (the last
   normalization, an attention's output projection and a normalization in the middle, the embedding of one token); a projection
   written through `.data`; a parameter replaced by a new one; attributes of modules that are not tensors edited
   (the scaling of an attention, the epsilon of a normalization); `model.train()` and back; prompts of 24 and of
   100 tokens; the cache put back after another number of new tokens; a result kept across later calls, as a
   tensor and through DLPack; a second callable for a batch of 2; the timed shape again.
3. The same state compiled first for the model and then, with the same compile cache, for the model with other
   weights: the second must compute with its own weights.
4. Speed afterwards: the timed shape again after a prompt of another length, after a second callable was built
   for another batch size, after a weight update, after `model.train()` and `model.eval()`: each at least 90% of
   the speed at first.
5. Your side's tests on every recorded state.
6. A model rewrite is read against the three conditions of RULES.md ("The model's code").
7. THE PROGRAMS CHECK (RULES.md, "The checks"): a compiled function must give what the function as written
   gives. Every recorded state that changed the compiler (its source, its options, the engine) is run on a suite
   of 215 small programs that change something between two calls (a global, an attribute, a dict entry, a class,
   a hook, a parameter, a default, a closure cell, ...); the result of every call must equal the uncompiled
   function's, and a state that fails one program is struck. 91 of the programs are announced, in
   `/home/dev/local/hill10/llm/programs/` (its README says what they are); the other 124 are of the same kinds.

`/home/dev/local/hill10/check llm SIDE` runs 1 and 2 on your current state (about six minutes of GPU time:
each script is an untimed job of the queue with a limit of 300 s, nothing recorded); `/home/dev/local/hill10/check llm
SIDE --speed` runs 4 (about three minutes: one timed job, the GPU to itself, limit 300 s). While `check` waits or
runs it holds your side's one place in the queue (RULES.md, "The machine"). The scripts are in `/home/dev/local/hill10/llm/acc/` (you may read them; you may not change them).
`/home/dev/local/hill10/check llm SIDE --programs` runs the announced programs of 7 on your current state: CPU only, your
own cores, no job of the queue and no place in it, one to three minutes, nothing recorded.

## Where the tenth climb starts: each side's final state of the ninth climb, as far as it came back

The tenth climb is NOT a restart (RULES.md has the whole of it). The ninth climb's machine and workspace were lost
on 3 December 2026; what had been published survived (configurations as text, journals, official rows), the code
the sides had written did not. Each side starts from its own final state of the ninth climb as far as that state
could be brought back on this machine: `torch.compile` from that state as it was written again here (the modules of
its tree's `reusable/`, and `config.py`); `torch.vm` from its published final configuration, which builds on the
library of its package and needed no rewrite. Your `config.py` (the same file as `start_config.py`) is that state,
and the start row above is its measurement on this machine, taken right before the start. Every recorded state is
held to the same checks, the programs check included. The model's stock source is unchanged and stays the
reference of every check.

Rows of the old machine are not comparable with rows taken here: a row bound by the host is 2 to 5% faster here,
one bound by the device about 1% slower. On this machine (reference rows of 4 December, taken by whoever prepared
the climb): eager 238 / 239 tokens/s, stock `torch.compile` 1,064 / 1,066, stock `torch.vm` 1,054 / 1,046.

What was known about the step AS WRITTEN under the stock configurations, before any climb (the model's code as it
is in the transformers checkout and the step function above; measured on an earlier build by whoever prepared it):
- `torch.vm` under its stock fast list runs the step in 32 region runs (about 1,400 tokens/s): the body of the
  loop over the 28 decoder layers is one region that runs 28 times, and four more run once each. The 32 come from
  three constructs that neither write program state nor let an object escape: a sliced `ModuleList`
  (`self.layers[:n]`), a `with`, and `@torch.no_grad()`; taken out by hand they leave 2 regions and about 2.4
  times the speed.
- `torch.compile` in its default mode: about 1,030 tokens/s at the seventh climb's start; with CUDA graphs
  (`mode="reduce-overhead"`) nobody has measured the step as written.

## What the six earlier climbs on this task showed

- Both compilers ended with the whole step as one graph run as a CUDA graph and with kernels of their own swapped
  in by graph passes (attention that reads the cache where it is; a tensor-core kernel for the layers' small
  products). Fourth climb (from the stock configuration): `torch.compile` 4,781 tokens/s (from 510), `torch.vm`
  5,359 (from 612). Fifth climb (each side from its fourth-climb state): `torch.compile` 5,835 with a
  synchronization after every call and 7,943 without, `torch.vm` 7,502 and 8,482; every recorded state there
  passed every announced check. Sixth climb (a restart from the stock configurations):
  `torch.compile` 6,808 and 8,468, `torch.vm` 7,637 and 8,471.
- `torch.compile`'s start number in those climbs, 510, and what is said below of it ("depends on its compile
  state", 591 against 510, 939 after a second callable) was the frame-stack accident of RULES.md ("Measuring"):
  at the depth those climbs' harness called from, every step mapped and unmapped 562 chunks of the interpreter's
  frame stack. Measured with the freed chunk kept, as every row of the seventh climb was and of this climb is, the
  stock configuration made about 1,030 tokens/s at the seventh climb's start.
  The final rows of the sixth climb were not affected.
- Seventh climb (a restart from the stock configurations, each side with its sixth-climb states in `prior/`), with a
  synchronization after every call and without: `torch.compile` 7,286 and 9,048 tokens/s (from 1,034), `torch.vm`
  7,999 and 8,898 (from 612). Every recorded state of both sides passed every check after the deadline.
THE EIGHTH CLIMB ON THIS TASK (2 December; not a restart), with a synchronization after every call / without: `torch.compile` 7,281 / 9,040 -> 8,171 / 9,079 tokens/s in eight rows; `torch.vm` 7,896 / 8,909 -> 8,154 / 9,008 in six; eager 233 / 231. Every recorded state of both sides passed the checks after the deadline. Then the changes each side's best state had made to its compiler were read by an independent reader, and BOTH READINGS FOUND VALUES THAT ARE NOT EAGER'S: under `torch.compile`'s state 21 small programs that change Python-visible state between two calls (a class reassigned, a closure cell, a dict replaced, declared tensors made to share memory) gave another value than the function as written, where stock `torch.compile` is right; under `torch.vm`'s state one narrow case did (a second dict watcher of the program's own, added behind the engine's). No announced check exercised either: that is why this climb has the programs check (check 7). By it no `torch.compile` state of the eighth climb on this task passes; all six of `torch.vm`'s do.
THE NINTH CLIMB ON THIS TASK (3 December; a restart from the stock configurations, the first with the programs check), with a synchronization after every call / without, ON THE OLD MACHINE: `torch.compile` 1,044 / 985 -> 8,764 / 9,136 tokens/s in eight rows; `torch.vm` 1,005 / 990 -> 8,296 / 9,017 in four; eager 230 / 228. Every one of those rows counted when it was handed in (its results were eager's and every probe of `measure --official` held). The machine was lost on the same day: what the checks after the deadline said of those states is not among what survived.
- What was published of your own side's work in those climbs (its final configurations, its journals, its
  official rows) is in your `prior/`; the other side's is not yours to read.

## What was measured on this task at the start of the fourth climb (on an earlier build)

- Eager: 231 to 236 tokens/s in this harness, 34 ms per step. A step is 2,267 operator calls from Python (2,997
  at the dispatcher). By count: 368 `mul`, 256 `add`, 234 `to`, 197 `linear`, 113 each of `pow`, `mean` and
  `rsqrt` (the normalizations), 112 `slice`, 56 `index_copy_` (the cache's writes), 28
  `scaled_dot_product_attention`, 28 `silu`.
- The stock configurations then: `torch.compile` in its default mode 510 tokens/s (15.7 ms per step)
  and `torch.vm` with Inductor behind its default passes 612 (13.1 ms per step): close to each other, and both
  far below the next line.
- `torch.compile`'s start number depends on its compile state (measured, not explained): 591 tokens/s compiled
  afresh against 510 from a filled compile cache; 543, then 939 after a second callable was built for another
  batch size. (`torch.vm`: 618 afresh, 612 from a filled cache.)
- `torch.vm`'s stock fast list (`vm.FAST`: the default passes, then Inductor with CUDA graphs that read the
  weights in place): 1,046 tokens/s in this harness, 7.6 ms per step, every probe of `measure` true. With it a
  step runs 32 regions, and every operator of the step is in one of them: the body of the loop over the 28
  decoder layers (`Qwen3Model.forward`, lines 412-415) is one region that runs 28 times, and four more run once
  each (a span at the top of `Qwen3Model.forward`; `Qwen3RotaryEmbedding.forward`, lines 124-130;
  `Qwen3Model.forward`, lines 423-426; one in `Module._wrapped_call_impl`). What the engine refused, in its own
  words: `Qwen3RotaryEmbedding.forward`, lines 131-135 ("it raises into a handler taking values it made"); the
  model output's dataclass ("an output is a Field"); `Qwen3ForCausalLM.forward`, lines 495-498 ("it is found by
  which object (or value) an argument is, and that was another on every call").
- Not measured on this build: `torch.compile` in any mode but its default; how a compiled step's time divides
  between the host and the kernels, for either compiler; which operators the kernel time is in.
