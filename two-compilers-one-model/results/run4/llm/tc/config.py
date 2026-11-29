"""What is timed for the torch.compile side: build(model, example_inputs, cache) returns the callable of one decode
step.

- torch.compile with the inductor backend and CUDA graphs (mode="reduce-overhead"). The cache's tensors are
  marked as static addresses by transformers' StaticLayer, so their in-place writes are replayed in the graph.
- The output of a CUDA graph lives in memory the next call overwrites, so it is cloned on the way out: the
  caller gets a tensor of its own, as from eager.
"""
import torch


def build(model, example_inputs, cache):
    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    compiled = torch.compile(step, mode="reduce-overhead")

    def fn(input_ids):
        return compiled(input_ids).clone()

    return fn
