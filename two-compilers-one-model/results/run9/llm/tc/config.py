"""What is timed for the torch.compile side: build(model, example_inputs, cache) returns the callable of one decode
step. The step function as written, compiled with the inductor backend under CUDA graphs (mode="reduce-overhead");
the result is cloned so that it belongs to the caller (the CUDA graph writes its output buffer again on the next call)."""
import torch


def build(model, example_inputs, cache):
    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    compiled = torch.compile(step, mode="reduce-overhead")

    def fn(input_ids):
        return compiled(input_ids).clone()

    return fn
