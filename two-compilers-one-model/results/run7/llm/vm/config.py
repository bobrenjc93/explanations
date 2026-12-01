"""What is timed for the torch.vm side: build(model, example_inputs, cache) returns the callable of one decode
step. The model's forward is called through `reusable.plain_lm.causal_lm_logits` (the same submodules in the same
order, every weight and attribute read from the model on every call, without the output dataclasses, the
decorators and the rotary embedding's context manager; the original forward where those would matter), so the
whole step is one region. Three block passes swap kernels in: `fuse_decode_attention` (one kernel for each
attention over the cache, read where it is), `fuse_skinny_linear` (one tensor-core kernel for the projections of
a layer that share an input) and `fuse_decode_layer` (`reusable.decode_layer`), which widens those kernels over
the nodes around them, so that a layer is five launches: the attention's launch also normalizes and rotates the
query and the new key and writes the new key and value into the cache; the gate and up products' launch also
computes silu(gate) * up; the product in front of a normalization (the attention's output projection, the MLP's
down projection) also adds the residual and leaves what the normalization needs, and the products behind it
(gate and up; query, key and value) scale their rows themselves; the cache's counters advance in one launch.
The region is lowered by `reusable.one_cuda_graph.InductorOneGraph`: Inductor compiles the graph, and one CUDA
graph bound to the region's constants (the weights and the cache, read and written where they are) runs it,
reading inputs that come back at the same address where they are; a region that is not of that kind goes to the
stock Inductor pass with CUDA graphs. (The five reusable modules are this side's own from the fifth climb; in
the seventh climb two things of the q/k/v products' launch changed in them: a block of it has 8 warps of 4 pairs
of loads, not 16 of 2, and the squares its rows are scaled by are asked for in front of the weights; and the
attention's launch asks for what its first warp prepares the query and the new key from in front of the cache's
rows, and every warp of it finds the softmax's largest score and sums its own weights, where the first warp did
both alone between two barriers; and the gate/up products' launch asks for its first warp's squares at once
behind the weights (16 loads it is compiled for), not one behind the other.)"""
import gc

import torch
from reusable.decode_attention import fuse_decode_attention
from reusable.decode_layer import fuse_decode_layer
from reusable.one_cuda_graph import InductorOneGraph
from reusable.plain_lm import causal_lm_logits
from reusable.skinny_linear import fuse_skinny_linear


def build(model, example_inputs, cache):
    def step(input_ids):
        return causal_lm_logits(model, input_ids, cache)[:, -1]

    # Garbage with finalizers (a tokenizer's, a loader's) is collected now: a finalizer that runs under the trace of
    # the step makes the engine refuse the step's own block and take a span inside the forward instead.
    gc.collect()
    passes = (
        *torch.vm.DEFAULT_PASSES,
        fuse_decode_attention,
        fuse_skinny_linear,
        fuse_decode_layer,
        torch.vm.passes.static_parameters,
        InductorOneGraph(),
    )
    return torch.vm(step, passes=passes)
