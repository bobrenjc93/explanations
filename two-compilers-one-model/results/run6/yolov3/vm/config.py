"""cfg5 with the batch norms folded into kept weights under vm.Unwritten (fuse_folded_convolutions)."""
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
    options = {"triton.cudagraphs": True, "max_complex_pointwise_cat_inputs": 1, "cat_fuse_computed_input_copies": True}
    inductor = vm.passes.Inductor(options, results_apart=True)
    passes = (*vm.DEFAULT_PASSES, fused.cascade_pools, fused.fuse_folded_convolutions, vm.passes.static_parameters, inductor)
    return vm(call, passes=passes)
