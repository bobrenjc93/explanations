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
400 timed calls, each followed by a `torch.cuda.synchronize()`. The harness goes on using the cache object it
gave you: it empties and refills it through the original model in eager mode, and puts its position back.
`build` may be called again in the same process for a cache of another batch size.
`/home/dev/local/hill4/llm/bench.py` is the whole of it.

Where each side starts (official measurements on this machine, the dashboard's configuration):
eager about 230 tokens/s (229 and 233 in the two measurements); `torch.compile` 510 tokens/s; `torch.vm` 612 tokens/s.

## What `measure` checks in every process, and the probes of `measure --official`

In every process, before and after the timing: a greedy decode of 63 new tokens for the 8 prompts through the
callable, eager bfloat16 and eager float32, each fed eager's previous token. At every step the callable's logits
must be eager's within the dashboard's rule for half precision (equal within 1e-4, or no further from float32
than 10 times what eager is), and its most likely tokens must be eager's as often as needed: at least
max(0.9, 1 - 2 * (1 - how often eager bfloat16's token is float32's)); in practice about 94%. (Token ids exactly
equal to eager's cannot be asked of code that rounds in another order: eager bfloat16 itself differs from float32
on about 3% of the tokens. The number of equal tokens is recorded in every row.)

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
   normalization, a query projection and a normalization in the middle, the embedding of one token); a projection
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

`/home/dev/local/hill4/check llm SIDE` runs 1 and 2 on your current state (about six minutes of the GPU, behind the
lock, nothing recorded); `/home/dev/local/hill4/check llm SIDE --speed` runs 4 (about three minutes, the GPU to
itself). The scripts are in `/home/dev/local/hill4/llm/acc/` (you may read them; you may not change them).

## What was measured on this task, on the build both sides start from (nothing else is known)

- Eager: 231 to 236 tokens/s in this harness, 34 ms per step. A step is 2,267 operator calls from Python (2,997
  at the dispatcher). By count: 368 `mul`, 256 `add`, 234 `to`, 197 `linear`, 113 each of `pow`, `mean` and
  `rsqrt` (the normalizations), 112 `slice`, 56 `index_copy_` (the cache's writes), 28
  `scaled_dot_product_attention`, 28 `silu`.
- The start configurations (the rows above): `torch.compile` in its default mode 510 tokens/s (15.7 ms per step)
  and `torch.vm` with Inductor behind its default passes 612 (13.1 ms per step): close to each other, and both
  far below the next line. One more observation, not
  explained: the three processes of `torch.compile`'s row found its compile cache filled (first call 6 s) and
  measured 516, 510 and 493; one earlier process that compiled afresh (first call 50 s) measured 591, with the
  same eager speed. `torch.vm` measured the same both ways (618 afresh, 612).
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
