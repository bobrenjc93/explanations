"""torch.compile as the performance dashboard's runner uses it: a function that calls the model, compiled with
the inductor backend in its default mode, without CUDA graphs. Where the torch.compile side of every climb starts."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    return torch.compile(call)
