"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step. START STATE: the recipe for a decode step over a static cache that ships in the package's library,
`torch.vm.library.decode_step`, every knob at its default: the model's plain forward (`decode_step.plain`: the
same submodules in the same order, every weight read from the model on every call) under the recipe's pass list
(`decode_step.passes(model)`: an attention step over the cache, the products of a few rows, a layer's products
with their norms, the counters in one launch, and one CUDA graph bound to the weights and the cache).
`python -m torch.vm library decode_step.passes` prints every knob with what it measured and what it costs in
error against the stock operators; `decode_step.KNOBS` names the pass each keyword goes to."""
import torch
from torch.vm.library import decode_step


def build(model, example_inputs, cache):
    return torch.vm(decode_step.plain(model, cache), passes=decode_step.passes(model))
