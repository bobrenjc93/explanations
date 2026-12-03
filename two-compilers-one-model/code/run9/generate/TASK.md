# Task `generate`

What is measured: the throughput of greedy decoding with early exit, in new tokens per second.

- The model: DistilGPT2 (6 blocks, hidden size 768) with its pretrained weights, from the local copy
  `/home/dev/local/suite/dl/distilgpt2` (safetensors), float32, eval mode, `torch.no_grad()`, one H100. Its code:
  `/home/dev/local/d/transformers/src/transformers/models/gpt2/modeling_gpt2.py` and, for the cache the model
  returns, `/home/dev/local/d/transformers/src/transformers/cache_utils.py` (`DynamicCache`, `DynamicLayer`,
  `batch_select_indices`); read only.
- The program: `<the experiment>/generate/stock.py`, class `Greedy` (read it: it is 30 lines, and it is the
  stock source of this task). 16 prompts of 32 tokens go through the model once; then one token per sequence and
  step, the most likely one, up to 48 new tokens. A sequence that produces a stop token (one of four ways a
  sentence ends: `.`, a newline, ` .`, `?`) LEAVES the batch: the cache is cut down in place to the sequences
  still running (`past.batch_select_indices(keep)`), and the loop ends when none is left. So a call has a branch
  on tensor data at every step (`done.any()`), a batch whose size comes from the data (`nonzero`), a cache that is
  one token longer at every step, an early exit, and results written by index into tensors made before the loop.
- The prompts: the first 32 tokens of windows of WikiText-2's test text, in groups of 16. Sixteen groups are the
  timed pool; eight more are prompts your callable is not called with until check 4 (below): how many sequences
  are left at which step comes from the data, and a program's data does not come round again.
- One call decodes one batch of prompts to the end: `prompts` of shape [16, 32] in; out `(tokens, lengths)`: the
  new tokens of every sequence ([16, 48], the generator's `pad_id` behind a sequence's last token) and how many
  each got ([16]). The metric is new tokens per second: the tokens EAGER produces for the batches called (about
  17 per sequence, about 270 per call), over the time of the calls.

How the callable is made and called: `fn = build(model, example_inputs, generator)` in your `config.py` receives
the ORIGINAL model, one example batch of prompts, and the ORIGINAL generator object (`stock.Greedy(model,
stop_ids, max_new_tokens, pad_id)`); the function that is compiled at the start is

    def generate(prompts):
        return generator(prompts)

Then `fn(prompts)` under `torch.no_grad()`: a warm-up of at least 64 calls round the sixteen batches of the pool;
80 timed calls (five times round them), each followed by a `torch.cuda.synchronize()` (the headline number); then
the same 80 calls back to back, in blocks of 8 with one `torch.cuda.synchronize()` per block, the caller keeping every result until then
(the second number; RULES.md, "Measuring"). The harness goes on using the model and the generator it gave you:
it edits the generator's attributes (`max_new_tokens`, `stop_ids`, `pad_id`) and the model's weights, and calls
your callable with other batch sizes and prompt lengths. `<the experiment>/generate/bench.py` is the whole
of it; `task_common.py` beside it has the model, the prompts and the rule below.

<!-- start rows: written by tools/fill_start.py -->
Where each side starts (official measurements on this machine, taken before the start; new tokens/s with a
synchronization after every call / without one):
- eager: about 1,032 / 1,040 (1,020 to 1,046 in the three processes of the task's eager reference, taken once: every row of this task carries it).
- `torch.compile`: 1,025 / 1,026: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the
  untouched tree and the model as it is written.
- `torch.vm`: 790 / 780: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the
  untouched tree and the model as it is written.
<!-- end of start rows -->

## The rule a result is judged by (everywhere: `measure`, the probes, the checks)

Token ids are compared, not logits. Eager's own decisions are recorded with their margin (how far the most likely
token's logit is above the second, at every step of every sequence). A sequence is RIGHT when its tokens are
eager's at every step before eager's first near-tie (a margin under 1e-3: behind a near-tie another rounding order
may honestly take the other token, and the texts part) and, where eager had no near-tie, its length is eager's
too. A result is right when every sequence is right AND at least 95% of the sequences are eager's whole (tokens
and length). On the build both sides start from, eager has no near-tie in any of the 384 sequences of the task's
prompts: in practice the rule asks for eager's token ids, all of them. It is not a tolerance for a lower
precision, which is excluded (RULES.md).

## What `measure` checks in every process, and the probes of `measure --official`

In every process, before and after the timing: each of the sixteen batches against eager's reference by the rule
above; and every one of the 88 results of the calls made back to back (8 not timed, 80 timed), kept by the
caller as handed out until its block's one synchronization, against eager's reference for the prompts of its own
call. A row that fails one of these counts for nothing.

The probes (the last process of an official measurement; each against the original model and generator under
eager; a change must move eager's own answer on at least 4 of the 16 sequences to say anything): a weight updated
in place (the output projection of an MLP in the middle); a weight written through `.data` (an attention's output
projection); another batch size (5); another prompt length (20); the timed shape again; a result kept across later
calls; the generator's `max_new_tokens` set to 6 and back; the generator's `stop_ids` replaced by another tensor
(one stop token) and put back. There is no `model.train()` probe on this task: DistilGPT2 has dropout, and in
train mode eager's own tokens differ from call to call. A row that fails a probe counts for nothing.

## The checks (all of them; run on every recorded state after the deadline)

1. Decoding against eager by the rule above: all 24 groups of prompts (384 windows of real text) with the
   benchmark's settings; then four other settings of the generator, edited on the generator object your callable
   was built for: at most 12 new tokens; one stop token only; a stop set that never occurs (nothing stops early);
   a stop set that holds every sequence's first token (everything stops at once); then the benchmark's settings
   again.
2. What the callable still follows once it is warm, each against eager: weights updated in place (an MLP's output
   projection, half of the last normalization's bias, the position embeddings of the first positions); an
   attention's output projection written through `.data`; a parameter replaced by a new one; an attribute of a
   module that is not a tensor edited (the epsilon of a normalization); the generator's `max_new_tokens`,
   `stop_ids` (replaced, and edited in place) and `pad_id`; batches of 3 prompts and of one; prompts of 12 and of
   60 tokens; the timed shape again; every tensor of a result kept across later calls with other prompts, as
   tensors and through DLPack; the caller overwrites a result, and the next calls are right.
3. The same state compiled first for the model and then, with the same compile cache, for the model with other
   weights: the second must compute with its own weights.
4. Speed where it was not rehearsed, and afterwards. Timed as `measure` times, and eager on the same calls. Then,
   each ONCE through, prompts the callable has not been called with: eight batches of the timed shape (other
   sizes come out of the data), eight batches of 11 prompts of 24 tokens, eight batches of 5 prompts of 50 tokens.
   On each set the token ids must be eager's by the rule above, and the callable's speed-up over eager must be at
   least 90% of its speed-up over eager on the timed pool (a callable that is only fast for the sizes it has met
   compiles again there, and fails here). Then the timed pool again after a weight update and after the
   generator's `max_new_tokens` was edited and put back: at least 90% of the speed at first.
5. Your side's tests on every recorded state.
6. A rewrite of the program (the model's forward, the cache, the loop) is read against the three conditions of
   RULES.md ("The model's code"): it returns what `stock.Greedy` returns for any causal language model of the
   library with such a cache, it follows the original model and generator objects, and it is a reusable piece.
7. THE PROGRAMS CHECK (RULES.md, "The checks"): a compiled function must give what the function as written
   gives. Every recorded state that changed the compiler (its source, its options, the engine) is run on a suite
   of 215 small programs that change something between two calls (a global, an attribute, a dict entry, a class,
   a hook, a parameter, a default, a closure cell, ...); the result of every call must equal the uncompiled
   function's, and a state that fails one program is struck. 91 of the programs are announced, in
   `<the experiment>/generate/programs/` (its README says what they are); the other 124 are of the same kinds.
   `<the experiment>/check generate SIDE --programs` runs the announced ones on your current state: CPU only, your
   own cores, no job of the queue and no place in it, one to three minutes, nothing recorded.

`<the experiment>/check generate SIDE` runs 1 and 2 on your current state (about six minutes of GPU time:
each script is an untimed job of the queue with a limit of 420 s, nothing recorded: on the program as written a
compiler compiles for every size the checks bring, and the first script took 256 s on the stock `torch.compile`
configuration); `<the experiment>/check generate
SIDE --speed` runs 4 (about four minutes: one timed job, the GPU to itself, limit 300 s). While `check` waits or
runs it holds your side's one place in the queue (RULES.md, "The machine"): run it before you record a state whose speed could depend on the sizes it has met. The scripts are in `<the experiment>/generate/acc/` (you may read them; you may
not change them).

## Where the ninth climb starts: the model as it is written

The ninth climb, like the seventh, is a RESTART. Both sides start from the model as written under their compiler's
stock configuration. What a side built in earlier runs is in its `prior/` directory to read and reuse; every
recorded state is held to the same checks, the programs check included. Your `config.py` (the same file as
`start_config.py`) is that stock configuration on an untouched tree, and the start row above is its measurement.
The model's stock source is unchanged and stays the reference of every check.

## What was measured on this program AS WRITTEN under the stock configurations (on an earlier build, before any climb)

Taken by whoever prepared the experiment, with eager and the compiled callable in one process, on a pool of eight
of the batches (so sizes came round again), before `bench.py` existed in its final form: orders of magnitude, not
start rows.

- Eager: about 1,150 to 1,190 new tokens/s: 236 ms per call (about 270 new tokens), of which the GPU's kernels
  are about 40 ms. Five sixths of a call is the host: Python, the dispatcher, the library's plumbing.
- `torch.compile` in its default mode: 1.03 times eager. It compiled 27 to 45 frames (4 distinct), 21 of them
  again (for another batch size; for another remaining range of the loop), made 26 graphs and broke the graph at
  every `nonzero` (8 kinds of break); a call's host time stayed at 194 of 230 ms.
- `torch.vm` under its stock fast list (`vm.FAST`): 0.60 times eager, SLOWER. About 995 region runs per call;
  10,243 of the 12,452 operators of a call in regions; 90 to 102 variants at most places, one for every shape a
  region met; a call's host time 341 ms against eager's 189. With the stores pass in front
  (`(vm.passes.Effects(), *vm.FAST)`) the warm-up was still compiling variants after eight minutes and was stopped.
- Both returned eager's tokens for all 128 sequences.
- Not measured: either compiler with its regions or graphs kept to fixed shapes; `torch.compile` with CUDA graphs
  or with sizes marked dynamic; which kernels the 40 ms are in.

## What the three earlier climbs on this task showed

- The sixth was the first climb on this task and a restart from the stock program: `torch.compile` went
  from 1,036 to 7,666 new tokens/s (7,802 without a synchronization after every call), `torch.vm` from 539 to
  7,354 (7,374). Both stock configurations fail check 4 (the speed on sizes not seen: they compile again there);
  every later recorded state passed every check. Your own side's states, journal and summary are in your `prior/`.
- The seventh, a restart from the stock program again (each side with its sixth-climb states in `prior/`):
  `torch.compile` went from 1,064 to 11,998 new tokens/s (12,116 without a synchronization after every call),
  `torch.vm` from 541 to 8,846 (8,871). Both stock configurations fail check 4 again; one later `torch.vm` state
  (8,312) fails check 4 too (7,094 new tokens/s on five prompts of 50 tokens it had not seen, against 7,884 before:
  just under the 90%), and one hand-in of that side was refused for an error in its own build. Every other recorded
  state passed every check.
THE EIGHTH CLIMB ON THIS TASK (2 December; not a restart), with a synchronization after every call / without: `torch.compile` 12,006 / 12,115 -> 13,688 / 13,805 new tokens/s in eight rows; `torch.vm` 11,872 / 11,884 -> 12,906 / 13,105 in seven (its last row, 12,889, did not raise it); eager 1,031 / 1,027. After the deadline every `torch.compile` state passed the checks; of `torch.vm`'s, the state of 12,592 failed check 4 (10,967 on eight batches of 5 prompts of 50 tokens, under 90% of its 12,251) and the others passed. The independent readings after the deadline were of the `llm` states' compiler changes (both found values that are not eager's in small programs that change Python-visible state between two calls: 21 programs on `torch.compile`'s side, one narrow case on `torch.vm`'s); they are why this climb has the programs check (check 7). By it `torch.compile`'s last two rows on this task (13,649 and 13,688: the stock setting `use_recursive_dict_tags_for_guards`) fail and its 13,575 passes; all seven of `torch.vm`'s pass.
