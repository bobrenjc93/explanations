"""torch.vm with its default passes and nothing else: torch.vm(fn). In today's engine the default keeps eager's
numerics bit for bit and lowers nothing to Inductor."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    return torch.vm(call)
