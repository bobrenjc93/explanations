"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step: the recipe for a decode step over a static cache that ships in the package's library,
`torch.vm.library.decode_step` (the model's plain forward under the recipe's pass list), with two knobs off their
defaults:
- `alone_up_to=262144`: the head (one product of 151,936 output features) goes through the library's
  tensor-core kernel for a few rows instead of cuBLAS;
- `config={"realize_opcount_threshold": 6}` (a patch of torch._inductor.config while the region is compiled):
  a pointwise expression of more than 6 operators that several nodes read is computed once. The rotary tables
  (cos and sin of position times frequency) are read by every layer's attention launch; at Inductor's default
  (30 operators) they are computed again for each of the 28 layers, in 6 launches a step."""
import torch
from torch.vm.library import decode_step


def build(model, example_inputs, cache):
    passes = decode_step.passes(model, alone_up_to=262144, config={"realize_opcount_threshold": 6})
    return torch.vm(decode_step.plain(model, cache), passes=passes)
