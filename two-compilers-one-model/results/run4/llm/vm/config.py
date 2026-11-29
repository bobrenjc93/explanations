"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step. The model's forward is called through `reusable.plain_lm.causal_lm_logits` (the same submodules in the same
order, without the output dataclasses, decorators and context managers), so the whole step is one region; the
stock fast list compiles it: the default passes, static parameters, Inductor with CUDA graphs that read the
weights in place."""
import torch
from reusable.plain_lm import causal_lm_logits


def build(model, example_inputs, cache):
    def step(input_ids):
        return causal_lm_logits(model, input_ids, cache)[:, -1]

    return torch.vm(step, passes=torch.vm.FAST)
