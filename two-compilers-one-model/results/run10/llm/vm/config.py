"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step: the recipe for a decode step over a static cache that ships in the package's library,
`torch.vm.library.decode_step` (the model's plain forward under the recipe's pass list), at its defaults, and
the process's heap in transparent huge pages (`torch.vm.library.host`): a region's entry checks what its trace
read (some 23,000 reads of modules, dicts and parameters all over the heap) before the CUDA graph may be
launched, and in 4 KB pages much of that walk is misses of the address translation cache. Asked for behind the
100th and the 250th call, when what the entry reads and what the recordings hold exist. Nothing the step
computes depends on it.

The lowering's run ahead (`ahead=True`, a keyword of the recipe handed to `one_cuda_graph`): the replay of the
step's one recorded CUDA graph is launched behind the argument checks, and the comparison of what the trace read
is made while the device already works; a launch whose comparison fails is taken back on the device.

The code in huge pages too (`host.huge_code()`, once, behind the 250th call): what a call does before that
launch is the interpreter, the bindings and the engine, run from 4 KB pages whose translations are gone after
the caller's wait for the device; each whole 2 MB of a library's code that the process has run is copied into an
anonymous huge page and moved over the original (the same bytes at the same addresses)."""
import torch
from torch.vm.library import decode_step, host


def build(model, example_inputs, cache):
    compiled = torch.vm(decode_step.plain(model, cache), passes=decode_step.passes(model, ahead=True))
    first, second = host.after_calls(100), host.after_calls(250)
    code = []

    def step(input_ids):
        out = compiled(input_ids)
        first()
        if second() is not None and not code:
            code.append(host.huge_code())
        return out

    step.compiled = compiled
    step.code = code
    return step
