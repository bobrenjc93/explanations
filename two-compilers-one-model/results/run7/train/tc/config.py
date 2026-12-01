"""What is timed for the torch.compile side: build(model, example_inputs, step) returns the callable that makes
one training step. Starts as the stock configuration: the stock program (step: stock.Step over the original
FSDP2-wrapped model and its optimizer) under torch.compile with the inductor backend in its default mode, without
CUDA graphs."""
import torch


def build(model, example_inputs, step):
    def train_step(tokens):
        return step(tokens)

    return torch.compile(train_step)
