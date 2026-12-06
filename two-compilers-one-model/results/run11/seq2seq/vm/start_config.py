"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. Starts as the stock configuration: the stock program (generator: stock.Greedy over the
original model) under torch.vm's default passes, then each region the engine finds compiled by Inductor."""
import torch


def build(model, example_inputs, generator):
    def generate(input_ids, attention_mask):
        return generator(input_ids, attention_mask)

    passes = (*torch.vm.DEFAULT_PASSES, torch.vm.passes.Inductor())
    return torch.vm(generate, passes=passes)
