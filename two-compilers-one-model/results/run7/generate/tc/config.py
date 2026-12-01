"""What is timed for the torch.compile side: build(model, example_inputs, generator) returns the callable that
decodes a batch of prompts.

The stock loop (stock.Greedy) is replaced by reusable.static_greedy.StaticGreedy over the same generator object: it
returns what the generator returns, for any causal language model of the library and any settings (read from the
generator at every call), but lays the work out so that torch.compile has graphs of fixed shapes: the library's
StaticCache instead of a cache that grows and is cut down, finished sequences masked instead of leaving the batch,
the prompts in one graph with symbolic sizes (its kernels launched from Inductor's C++ wrapper: a prompt pass is
about 130 launches, and from Python their launching, not the GPU, is what a prompt pass takes), and the decoding steps 1 at a time in one Inductor graph under CUDA
graphs, with one look at the data (how many sequences still run) per graph call; while at least 1 sequences
were running at the last count, the next graph call is launched before the count of the running one is read
(the GPU does not wait for the host between graph calls; a call launched after the last sequence finished
produces masked steps only).

Graph passes of this side swap kernels of its own into the step graph (reusable.decode_kernels, reusable.graph_passes;
each operator falls back to PyTorch's own operators for inputs its kernel does not cover):
- SingleQueryAttentionPass (pre-grad): scaled_dot_product_attention with one query position over the static cache,
  together with the two index_copy_ calls that write the step's key and value into the cache and the bias of the
  projection that made query, key and value, becomes one launch (attention_step); PyTorch's path is two batched
  products with the scaling of the whole key tensor, the mask and the softmax in kernels between them.
- AddNormPass (pre-grad): layer_norm(addmm(bias, x, W) + residual) becomes mm and one launch that adds bias and
  residual and normalizes (add_norm returns the sum and its normalization); where the cache's position counter is
  read by the attention only, its advance goes into this launch too (add_norm_advance).
- AddmmToMm (post-grad): what addmm is left becomes mm + bias, so that the bias is added in the kernel that reads the
  product instead of being copied into the product's output first.
"""
import torch
from reusable.decode_kernels import AddNormPass, SingleQueryAttentionPass
from reusable.graph_passes import AddmmToMm
from reusable.static_greedy import StaticGreedy


def build(model, example_inputs, generator):
    options = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": AddmmToMm(),
               "pre_grad_custom_pass": [SingleQueryAttentionPass(), AddNormPass()]}
    return StaticGreedy(generator, rows=example_inputs[0].shape[0], steps=1, ahead=1,
                        compile_prefill=lambda f: torch.compile(f, dynamic=True, options={"cpp_wrapper": True}),
                        compile_advance=lambda f: torch.compile(f, dynamic=False, options=options))
