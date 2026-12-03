"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step: the recipe for a decode step over a static cache that ships in the package's library,
`torch.vm.library.decode_step` (the model's plain forward under the recipe's pass list), at its defaults."""
import torch
from torch.vm.library import decode_step


def build(model, example_inputs, cache):
    passes = decode_step.passes(model)
    return torch.vm(decode_step.plain(model, cache), passes=passes)
