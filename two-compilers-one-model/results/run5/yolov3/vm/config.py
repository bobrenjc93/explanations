"""What is timed for the torch.vm side: build(model, example_inputs) returns the callable.

1. The model, with reusable pieces (tree/reusable): the detection layers get a forward that stores nothing on the
   module (reusable.yolo.grid_free: the grid is computed from the prediction's shape, the decode is plain
   operators), and the convolutions' weights are laid out channels-last where they are
   (reusable.layout.channels_last_weights: the same Parameters with the same values).
2. One graph: with that forward the whole model is one region under torch.vm's default passes.
3. Kernels, swapped in by block passes of torch.vm.cudnn_fused: convolution + batch norm + LeakyReLU (+ the
   residual add) as one cuDNN kernel that reads the weight in place and takes the batch norm as a per-channel
   scale and shift computed on every call (fuse_convolutions); the max pools of the spatial pyramid as a
   cascade of one-dimensional pools (cascade_pools). The rest of the graph is compiled by Inductor and runs as
   a CUDA graph that reads the weights in place (static_parameters).
4. The way into and out of that graph (torch.vm's Inductor pass; nothing to write here but results_apart):
   the region calls the recording bound to its weights, without Inductor's wrappers; it starts the replay
   before it checks what its trace read (the check then runs while the GPU works); and with results_apart the
   last operators (the decode of the three heads and their concatenation) run behind the graph and write the
   results into memory of the call, so no result is copied out of the graph's memory."""
import torch
import torch.vm.cudnn_fused as fused
import reusable.layout
import reusable.yolo


def build(model, example_inputs):
    reusable.yolo.grid_free(model)
    reusable.layout.channels_last_weights(model)

    def call(*args, **kwargs):
        return model(*args, **kwargs)

    vm = torch.vm
    # A cat is one kernel of masked loads over all its inputs only where each input is cheap; where an input is
    # all of a computed buffer its copy into the concatenation is fused into the kernel that computes it.
    options = {"triton.cudagraphs": True, "max_complex_pointwise_cat_inputs": 1, "cat_fuse_computed_input_copies": True}
    inductor = vm.passes.Inductor(options, results_apart=True)
    passes = (*vm.DEFAULT_PASSES, fused.cascade_pools, fused.fuse_convolutions, vm.passes.static_parameters, inductor)
    return vm(call, passes=passes)
