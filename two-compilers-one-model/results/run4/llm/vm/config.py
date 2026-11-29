"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step. The model's forward is called through `reusable.plain_lm.causal_lm_logits` (the same submodules in the same
order, without the output dataclasses, decorators and context managers), so the whole step is one region. Two
block passes swap kernels in: one kernel (`reusable.decode_attention`) for each attention over the cache, and
one tensor-core kernel (`reusable.skinny_linear`) for the projections that share an input (query, key and value;
gate and up). The stock fast list compiles the rest: the default passes, static parameters, Inductor with CUDA
graphs that read the weights in place."""
import torch
from reusable.decode_attention import fuse_decode_attention
from reusable.plain_lm import causal_lm_logits
from reusable.skinny_linear import fuse_skinny_linear


def build(model, example_inputs, cache):
    def step(input_ids):
        return causal_lm_logits(model, input_ids, cache)[:, -1]

    passes = (
        *torch.vm.DEFAULT_PASSES,
        fuse_decode_attention,
        fuse_skinny_linear,
        torch.vm.passes.static_parameters,
        torch.vm.passes.Inductor({"triton.cudagraphs": True}),
    )
    return torch.vm(step, passes=passes)
