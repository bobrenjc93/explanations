"""torch.vm with the pass list it ships as vm.FAST: the default passes, weights marked static, Inductor with CUDA
graphs that read the weights in place."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    return torch.vm(call, passes=torch.vm.FAST)
