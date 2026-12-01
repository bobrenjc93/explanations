"""What is timed for the torch.compile side: build(model, example_inputs, cache) returns the callable of one decode
step. Starts as the performance dashboard's configuration: its runner compiles a function that calls the model,
with the inductor backend in its default mode and without CUDA graphs."""
import torch


def build(model, example_inputs, cache):
    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    return torch.compile(step)
