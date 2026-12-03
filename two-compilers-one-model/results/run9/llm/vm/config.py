"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step: the recipe for a decode step over a static cache that ships in the package's library,
`torch.vm.library.decode_step` (the model's plain forward under the recipe's pass list), at its defaults, and
the process's heap in transparent huge pages (`torch.vm.library.host`): a region's entry checks what its trace
read (some 23,000 reads of modules, dicts and parameters all over the heap) before the CUDA graph may be
launched, and in 4 KB pages much of that walk is misses of the address translation cache. Asked for behind the
100th and the 250th call, when what the entry reads and what the recordings hold exist. Nothing the step
computes depends on it."""
import torch
from torch.vm.library import decode_step, host


def build(model, example_inputs, cache):
    compiled = torch.vm(decode_step.plain(model, cache), passes=decode_step.passes(model))
    first, second = host.after_calls(100), host.after_calls(250)

    def step(input_ids):
        out = compiled(input_ids)
        first()
        second()
        return out

    step.compiled = compiled
    return step
