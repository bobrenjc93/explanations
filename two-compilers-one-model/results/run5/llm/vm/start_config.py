"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step. Starts as the performance dashboard's configuration: the default passes, then each region the engine finds
compiled by Inductor."""
import torch


def build(model, example_inputs, cache):
    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    passes = (*torch.vm.DEFAULT_PASSES, torch.vm.passes.Inductor())
    return torch.vm(step, passes=passes)
