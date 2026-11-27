"""What is timed for the torch.vm side: build(model, example_inputs) returns the callable.

The default passes with additions a user of torch.vm writes: Effects() lets a region hold the writes of its
code to objects that outlive it (YOLOLayer.forward stores self.grid, self.nx, self.ny, self.ng on every call), and
torch.tensor is declared a call that only computes (it runs aten::detach_ on the tensor it has just made). With
them the whole forward is one region. Its graph is rewritten by two block passes of torch.vm.passes
(split_max_pools: the 9x9 and 13x13 pools of the spatial pyramid as chains of 5x5; FoldBatchNorm: each
evaluation-mode batch norm folded into its convolution, guarded by vm.Unwritten on the weights it read) and
compiled by Inductor with CUDA graphs that read the weights in place (static_parameters)."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    vm = torch.vm
    # Inductor's options: CUDA graphs; and a cat is a kernel of masked loads over all its inputs only where each
    # input is cheap (the three detection layers' sigmoid/exp chains are otherwise evaluated for every element).
    inductor = {"triton.cudagraphs": True, "max_complex_pointwise_cat_inputs": 1}
    base = vm.configure(vm.DEFAULT_PASSES, pure_calls={"pure": (torch.tensor,)})
    lower = vm.passes.FoldBatchNorm(vm.passes.static_parameters, vm.passes.Inductor(inductor))
    return vm(call, passes=(*base, vm.passes.Effects(), vm.passes.split_max_pools, lower))
