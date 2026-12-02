"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. START STATE: the recipe for greedy decoding with early exit that ships in the package's
library, `torch.vm.library.greedy_decode`, every knob at its default: a loop driver over a static cache with
finished sequences masked, the model's plain forward, and ONE compiled step for every number of sequences still
running (`running_rows="mask"`: the step's kernels are handed which rows run). It follows the original generator
(the model, the stop tokens, `max_new_tokens` and `pad_id` are read from it on every call) and warms itself up on
the example. `python -m torch.vm library greedy_decode.generator` prints every knob with what it measured;
`made.report()` says what the driver did, `made.compiled` is the function of `torch.vm` for `vm.explain`.

Changed from the start state (both are in the tree's library, torch/vm/library):
- `ahead=True` (greedy.Greedy): the driver queues the next run of the step function (8 steps) BEFORE it reads the
  exit of the run before: that flag is written to the state by the run, copied to pinned memory behind it, and
  an event behind the copy is waited for, not the stream. The device is never idle between two runs (a read cost
  about 157 us per run with the device idle); no run is queued beyond what `max_new_tokens` needs.
- rows.Kernels(gelu=True), the default now: a product that only the tanh GELU reads takes the GELU into its
  kernel (one launch less per layer and step).
- an ahead driver queues the prompt's chunks first and writes the loop's state while they run
  (greedy.Greedy._decode_into_ahead; the driver that waits is as it was).
- `plain.Gpt2(joint_cache=True)`: the driver's own cache keeps a layer's keys and values in ONE tensor ([rows,
  heads, slots, 2, D]; the transformers library's StaticLayer with one index_copy_ per update), and the attention
  kernel reads keys and values whose slots are a fixed number of elements apart: one cache write per layer and
  step instead of two (6 launches a step fewer; 17.39 ms a call against 17.93 in my own timing)."""
from torch.vm.library import greedy_decode, plain


def build(model, example_inputs, generator):
    example = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
    return greedy_decode.generator(model, follow=generator, example=example, ahead=True, decoder=plain.Gpt2(joint_cache=True))
