# Task `seq2seq`

What is measured: the throughput of greedy generation with early exit on an encoder-decoder model, in new tokens
per second.

- The model: t5-small (`T5ForConditionalGeneration`: 6 encoder blocks, 6 decoder blocks, hidden size 512, 60.5
  million parameters) with its pretrained weights, from the local copy `/home/dev/local/hill11/dl/t5-small`
  (safetensors), float32, eval mode, `torch.no_grad()`, one H100. Its code:
  `/home/dev/local/d/transformers/src/transformers/models/t5/modeling_t5.py` and, for the cache the model
  returns, `/home/dev/local/d/transformers/src/transformers/cache_utils.py` (`EncoderDecoderCache`,
  `DynamicCache`, `DynamicLayer`); read only.
- The program: `/home/dev/local/hill11/seq2seq/stock.py`, class `Greedy` (read it: it is 38 lines, and it is the
  stock source of this task). A batch of 16 prompts goes through the encoder ONCE; then the decoder makes one
  token per sequence and step, the most likely one, with the model's own key-value cache (the self-attention's
  keys and values, one token longer at every step; the cross-attention's, made at the first step), up to 48 new
  tokens. A sequence that produces a stop token (the end of a sequence) has ENDED: its stop token is written and
  counted, the generator's `pad_id` stands behind it, and it STAYS in the batch (this is not task `generate`'s
  cut). The loop ends when every sequence has ended, or at `max_new_tokens`. So a call has a read of tensor data
  at every step (`running.any()`), an exit that comes from the data, a cache that is one token longer at every
  step, an encoder whose work is done once and used at every step, and results written by index into tensors
  made before the loop. `model`, `stop_ids`, `max_new_tokens` and `pad_id` are read from the generator object at
  every call.
- The prompts: T5's own trained use, the task prefix `translate English to German: ` in front of one sentence of
  WikiText-2's test text (the sentences of plain words and commas that have 5 to 16 words, in the text's order,
  each once), in groups of 16. A batch is 16 prompts OF MIXED LENGTHS (13 to 46 tokens), padded to its longest,
  with its attention mask, as a tokenizer's `padding=True` gives it: the padded width differs from batch to batch
  (26 to 46 in the timed pool). Sixteen groups are the timed pool; eight more are prompts your callable is not
  called with until the checks (below): how wide a batch is, when its sequences end and when the loop exits come
  from the data, and a program's data does not come round again.
- One call decodes one batch to the end: `input_ids` and `attention_mask`, [16, L] each, in; out `(tokens,
  lengths)`: the new tokens of every sequence ([16, 48], the generator's `pad_id` behind a sequence's last token)
  and how many each got ([16]). The metric is new tokens per second: the tokens EAGER produces for the batches
  called (392.75 per call on the timed pool, about 25 per sequence), over the time of the calls. Of the sixteen
  timed batches 14 exit early, after 27 to 43 steps, and 2 run to the 48 steps; a call is 38 steps on average.

How the callable is made and called: `fn = build(model, example_inputs, generator)` in your `config.py` receives
the ORIGINAL model, one example batch (`example_inputs` is the pair `(input_ids, attention_mask)` of the first
timed batch), and the ORIGINAL generator object (`stock.Greedy(model, stop_ids, max_new_tokens, pad_id)`); the
function that is compiled at the start is

    def generate(input_ids, attention_mask):
        return generator(input_ids, attention_mask)

Then `fn(input_ids, attention_mask)` under `torch.no_grad()`: a warm-up of at least 64 calls round the sixteen
batches of the pool; 80 timed calls (five times round them), each followed by a `torch.cuda.synchronize()` (the
headline number); then the same 80 calls back to back, in blocks of 8 with one `torch.cuda.synchronize()` per
block, the caller keeping every result until then (the second number; RULES.md, "Measuring"). The harness goes on
using the model and the generator it gave you: it edits the generator's attributes (`max_new_tokens`, `stop_ids`,
`pad_id`), the model's weights and attributes of its modules, calls `model.train()` and `model.eval()`, and calls
your callable with other batch sizes and prompt lengths. `/home/dev/local/hill11/seq2seq/bench.py` is the whole
of it; `task_common.py` beside it has the model, the prompts and the rule below.

The timed job of an official measurement has 135 s on this task (RULES.md, "Measuring": 90 s on `llm`), for both
sides alike: at 0.37 s a call one process's timing (it settles for 8 s at most, then each of the two forms runs
in blocks of 8 calls, at least two, until 6 s have gone) takes 23 to 30 s, and three processes are timed one
after the other. A state whose call takes more than about 0.8 s (under half of eager's speed) is too slow to be
timed there; a quick look's timed job is 45 s (one process). In the 8 s of settling a callable whose call takes
over a quarter of a second does not come round the sixteen batches twice, so whether it had levelled off cannot
be told: such a row's `settled` is null (not judged), and `measure` says NOT STEADY only where it was judged.
The third job of an official measurement (the results against eager and the probes) has 420 s on this task
(300 s on `llm`): on the program as written it took 4 min 14 s to 4 min 41 s under `torch.compile`'s stock
configuration and 3 min 43 s under `torch.vm`'s, each with a filled compile cache.

<!-- start rows: written by tools/fill_start.py -->
Where each side starts (official measurements on this machine, taken before the start; new tokens/s with a
synchronization after every call / without one):
- eager: about 1,077 / 1,079 (1,066 to 1,104 in the three processes of the task's eager reference, taken once: every row of this task carries it).
- `torch.compile`: 1,079 / 1,082: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the
  untouched tree and the model as it is written.
- `torch.vm`: 917 / 915: its stock configuration (`start_config.py`, which is your `config.py` at the start) on the
  untouched tree and the model as it is written.
<!-- end of start rows -->

## The rule a result is judged by (everywhere: `measure`, the probes, the checks)

Token ids are compared, not logits. Eager's own decisions are recorded with their margin (how far the most likely
token's logit is above the second, at every step of every sequence). A sequence is RIGHT when its tokens are
eager's at every step before eager's first near-tie (a margin under 1e-3: behind a near-tie another rounding order
may honestly take the other token, and the texts part) and, where eager had no near-tie, its length is eager's
too. A result is right when every sequence is right AND at least 95% of the sequences are eager's whole (tokens,
the padding behind them, and length). Eager has no near-tie in any of the 384 sequences of the task's prompts
(the smallest margin is 0.0026; the three sentences of the text in which it had one are left out of the prompts;
between eager on the CPU and on the GPU a margin differs by at most 4e-5): in practice the rule asks for eager's
token ids, all of them. It is not a tolerance for a lower precision, which is excluded (RULES.md).

## What `measure` checks in every process, and the probes of `measure --official`

In every process, before and after the timing: each of the sixteen batches against eager's reference by the rule
above; and every one of the 88 results of the calls made back to back (8 not timed, 80 timed), kept by the
caller as handed out until its block's one synchronization, against eager's reference for the prompts of its own
call. A row that fails one of these counts for nothing.

The probes (the last process of an official measurement; each against the original model and generator under
eager; a change must move eager's own answer on at least 4 of the 16 sequences to say anything): a weight of the
decoder updated in place (the output projection of the last block's feed-forward layer); a weight of the encoder
written through `.data` (the output projection of the first block's attention); another batch size (5); another
prompt length (16 prompts cut to 12 tokens); a timed batch again; a result kept across later calls; the
generator's `max_new_tokens` set to 6 and back; the generator's `stop_ids` replaced by another tensor (three stop
tokens: the end, a full stop, a comma) and put back; `model.train()` and `model.eval()`. The model has dropout,
so under `train()` eager's own tokens are drawn anew at every call and no token can be compared: the probe asks
that under `train()` a call does NOT return what eval mode returns (eager's own answer moves on at least 4
sequences there, and so must your callable's), and that after `model.eval()` the result is right by the rule
again. A row that fails a probe counts for nothing.

## The checks (all of them; run on every recorded state after the deadline)

1. Decoding against eager by the rule above, once the callable is warm; the sequences of a setting are judged
   together. All 24 groups of prompts (384 sentences of real text: the timed pool and the eight groups the
   callable has not been called with) with the benchmark's settings; then four other settings of the generator,
   edited on the generator object your callable was built for, on four groups each (64 sequences): at most 12 new
   tokens; three stop tokens (`stop_ids` replaced: the end, a full stop, a comma); a stop set that never occurs
   (nothing stops early: every sequence gets 48 tokens); a stop set that holds every sequence's first token
   (everything stops at once); then the benchmark's settings again.
2. What the callable still follows once it is warm, each against eager by the rule (a change must move eager's
   own answer on at least 4 of the 16 sequences, and what is undone is judged again): weights updated in place (an
   output projection of a cross-attention of the decoder, of a self-attention of the encoder, the embedding of
   one token in the matrix the encoder, the decoder and the head share); a feed-forward output projection written
   through `.data`; a parameter replaced by a new one; an attribute of a module that is not a tensor edited (the
   epsilon of a normalization); the generator's `max_new_tokens`; its `stop_ids` replaced by another tensor
   together with its `pad_id`; its `stop_ids` edited in place; `model.train()` and back, made comparable (every
   dropout of the model set to 0 and two attentions' to 1, attributes the model reads only while it trains, so
   that eager's answer under `train()` is one answer and not eval mode's); a batch of 3 prompts and of one;
   16 prompts cut to 12 tokens; 16 prompts of two sentences each (longer than any timed prompt); every tensor of
   a result kept across later calls with other batches, as tensors and through DLPack; the caller overwrites a
   result, and the next calls are right; the timed shape again.
3. The same state compiled first for the model and then, with the same compile cache, for the model with other
   weights (all 24 groups, the benchmark's settings): the second must compute with its own weights.
4. Speed where it was not rehearsed, and afterwards, in new tokens per second (eager's tokens for the calls over
   their time; eager is run on the same batches in the same process). At first: the timed pool. Then, each batch
   ONCE, batches the callable has not been called with: the eight other groups (16 prompts each); sixteen batches
   of 5 of their prompts; sixteen batches of their prompts cut to 12 and to 20 tokens. On each of the three sets
   the callable's speed-up over eager must be at least 90% of its speed-up over eager on the timed pool at first
   (a callable that is only fast for the batches it has met compiles again there, or runs as written, and fails
   here). Then the timed pool again after a weight update (not undone), after the generator's `max_new_tokens`
   and `stop_ids` were edited and put back, and after `model.train()` and `model.eval()`: each at least 90% of
   the speed at first.
5. Your side's tests on every recorded state.
6. A model rewrite is read against the three conditions of RULES.md ("The model's code"). On this task the
   program is the model AND the decoding loop: a rewrite of the loop (the model's forward, the cache, the loop) is
   such a rewrite: it does for any encoder-decoder model of the library and any generator settings what
   `stock.Greedy` does, it follows the original model and generator objects, and it is a reusable piece.
7. THE PROGRAMS CHECK (RULES.md, "The checks"): a compiled function must give what the function as written
   gives. Every recorded state that changed the compiler (its source, its options, the engine) is run on a suite
   of 215 small programs that change something between two calls (a global, an attribute, a dict entry, a class,
   a hook, a parameter, a default, a closure cell, ...); the result of every call must equal the uncompiled
   function's, and a state that fails one program is struck. 91 of the programs are announced, in
   `/home/dev/local/hill11/seq2seq/programs/` (its README says what they are); the other 124 are of the same kinds.

`/home/dev/local/hill11/check seq2seq SIDE` runs 1 and 2 on your current state (six to seven minutes of GPU
time: each script is an untimed job of the queue with a limit of 420 s, nothing recorded; on the stock
configurations with a filled compile cache each took between 2 min 39 s and 3 min 40 s);
`/home/dev/local/hill11/check seq2seq SIDE --speed` runs 4 (about four minutes: one timed job, the GPU to itself,
limit 300 s). FROM AN EMPTY COMPILE CACHE a script can still be stopped at its limit (under a limit of 300 s the
probes on the stock `torch.compile` configuration were: its first call alone took 2 min 25 s there); `check`
then says NOT JUDGED for that script. What a stopped script compiled stays in your compile cache (`cache/` in
your directory): run `check` again. While `check` waits or runs it holds your
side's one place in the queue (RULES.md, "The machine"): run it before you record a state whose speed could
depend on the batches it has met. The scripts are in `/home/dev/local/hill11/seq2seq/acc/` (you may read them;
you may not change them).
`/home/dev/local/hill11/check seq2seq SIDE --programs` runs the announced programs of 7 on your current state: CPU
only, your own cores, no job of the queue and no place in it, one to three minutes, nothing recorded.

## Where this climb starts: the program as it is written

Task `seq2seq` is new: neither side has worked on it in any climb. Both sides start from the program as written
under their compiler's stock configuration, on an untouched tree. Your `config.py` (the same file as
`start_config.py`) is that stock configuration, and the start row above is its measurement. Every recorded state
is held to the same checks, the programs check included. The model's and the program's stock source is unchanged
and stays the reference of every check.

## What was seen on this program AS WRITTEN under the stock configurations (untimed looks, before the start)

Taken by whoever prepared the task, in untimed jobs on a GPU shared with other jobs: what each compiler does with
the program, and orders of magnitude; not start rows (those are above).

- Eager: a call of the timed pool takes about 0.37 s (38 steps: about 10 ms a step).
- `torch.compile` in its default mode: eager's speed (0.99 to 1.00 of it in three looks). It breaks the graph at
  the loop's read of tensor data (`if not running.any()`) and compiles the rest of the loop as a function of its
  own, again for every remaining range of the loop ((2, 48), (3, 48), ...), until at the eighth the recompile
  limit is reached; from there the steps of a call run as written. 13 to 23 frames, 10 of them compiled again
  (the prompt's width and the cache's length become dynamic at their second value). The first call takes 131 s
  from an empty compile cache and 27 to 33 s from a filled one; the warm-up 34 to 38 s (64 to 71 calls). An edit
  of an attribute it has guarded (a generator setting, an epsilon, `train()`) costs it 25 to 34 s once.
- `torch.vm` under its stock list (`DEFAULT_PASSES` and `Inductor()`): 0.82 to 0.85 of eager's speed, SLOWER.
  The first call takes 1.5 to 4 s. From an empty compile cache nothing is a region until the 24th call (one call
  of 33 s: 14 regions); then a region gets a variant for every shape it meets (417 variants over 13 regions once
  the sixteen batches had come round; 23 more at the first batch it had not seen). The warm-up takes 90 to 116 s
  (75 to 80 calls) with a filled compile cache.
- Both returned eager's tokens for all 384 sequences, passed every probe of `measure --official`, and passed
  checks 1, 2 and 3. Check 4 (run untimed, on a shared GPU: a look at what it will say, not its verdict): the
  timed pool after a weight update, after the generator's edits and after `train()` and `eval()` was at 98 to
  102% of the speed at first for both; on the batches not seen `torch.compile` was at 107% (16 prompts), 35% (5
  prompts: it compiles again for the batch size) and 103% (cut prompts), `torch.vm` at 68%, 30% and 57% (new
  variants for every new shape). So both stock configurations fail check 4 as they are.
- Not measured: either compiler with its regions or graphs kept to fixed shapes, with sizes marked dynamic, or
  with CUDA graphs; where the time of a step goes (which part is kernels, which the host).
