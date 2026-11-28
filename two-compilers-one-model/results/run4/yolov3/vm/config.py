"""What is timed for the torch.vm side: build(model, example_inputs) returns the callable.

The model's detection layers get a forward that stores nothing on the module (reusable.yolo.grid_free: the grid
is computed from the prediction's shape, the decode is plain operators), so the whole forward is one region with
torch.vm's default passes. The region is compiled by Inductor and run as a CUDA graph that reads the weights in
place (static_parameters)."""
import torch
import reusable.yolo


def build(model, example_inputs):
    reusable.yolo.grid_free(model)

    def call(*args, **kwargs):
        return model(*args, **kwargs)

    vm = torch.vm
    # A cat is one kernel of masked loads over all its inputs only where each input is cheap.
    inductor = vm.passes.Inductor({"triton.cudagraphs": True, "max_complex_pointwise_cat_inputs": 1})
    return vm(call, passes=(*vm.DEFAULT_PASSES, vm.passes.static_parameters, inductor))
