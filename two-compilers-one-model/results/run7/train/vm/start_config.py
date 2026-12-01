"""What is timed for the torch.vm side: build(model, example_inputs, step) returns the callable that makes one
training step. Starts as the stock configuration: the stock program (step: stock.Step over the original
FSDP2-wrapped model and its optimizer) under torch.vm's default passes, then each region the engine finds compiled
by Inductor."""
import torch


def build(model, example_inputs, step):
    def train_step(tokens):
        return step(tokens)

    passes = (*torch.vm.DEFAULT_PASSES, torch.vm.passes.Inductor())
    return torch.vm(train_step, passes=passes)
