"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. START STATE: the recipe for greedy decoding with early exit that ships in the package's
library, `torch.vm.library.greedy_decode`, every knob at its default: a loop driver over a static cache with
finished sequences masked, the model's plain forward, and ONE compiled step for every number of sequences still
running (`running_rows="mask"`: the step's kernels are handed which rows run). It follows the original generator
(the model, the stop tokens, `max_new_tokens` and `pad_id` are read from it on every call) and warms itself up on
the example. `python -m torch.vm library greedy_decode.generator` prints every knob with what it measured;
`made.report()` says what the driver did, `made.compiled` is the function of `torch.vm` for `vm.explain`."""
from torch.vm.library import greedy_decode


def build(model, example_inputs, generator):
    example = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
    return greedy_decode.generator(model, follow=generator, example=example)
