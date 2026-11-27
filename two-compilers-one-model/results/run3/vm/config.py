"""What is timed for the torch.vm side: build(model, example_inputs) returns the callable.

The default passes with additions a user of torch.vm writes: Effects() lets a region hold the writes of its
code to objects that outlive it (YOLOLayer.forward stores self.grid, self.nx, self.ny, self.ng on every call), and
torch.tensor is declared a call that only computes (it runs aten::detach_ on the tensor it has just made). With
them the whole forward is one region. It is compiled by Inductor with CUDA graphs that read the weights in place
(static_parameters), as torch.vm.FAST does."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    base = torch.vm.configure(torch.vm.DEFAULT_PASSES, pure_calls={"pure": (torch.tensor,)})
    passes = (*base, torch.vm.passes.Effects(), torch.vm.passes.static_parameters, torch.vm.passes.Inductor({"triton.cudagraphs": True}))
    return torch.vm(call, passes=passes)
