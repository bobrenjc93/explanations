"""What is timed for the torch.compile side: build(model, example_inputs, generator) returns the callable that
decodes a batch of prompts. Starts as the stock configuration: the stock program (generator: stock.Greedy over the
original model) under torch.compile with the inductor backend in its default mode, without CUDA graphs."""
import torch


def build(model, example_inputs, generator):
    def generate(input_ids, attention_mask):
        return generator(input_ids, attention_mask)

    return torch.compile(generate)
