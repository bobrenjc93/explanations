"""torch.vm with its default passes, then each region compiled by Inductor in its default mode: the same form as
the configuration the torch.vm side of the second climb started from. Where the torch.vm side of the third starts."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    passes = (*torch.vm.DEFAULT_PASSES, torch.vm.passes.Inductor())
    return torch.vm(call, passes=passes)
