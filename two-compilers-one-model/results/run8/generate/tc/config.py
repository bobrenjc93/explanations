"""What is timed for the torch.compile side: build(model, example_inputs, generator) returns the callable that
decodes a batch of prompts.

The stock loop (stock.Greedy) is replaced by reusable.greedy_loop.GreedyLoop over the same generator object: it
returns what the generator returns, for any causal language model of the library and any settings (read from the
generator at every call), but lays the work out so that torch.compile has graphs of fixed shapes: the library's
StaticCache instead of a cache that grows and is cut down, finished sequences masked instead of leaving the batch,
the prompts in one graph with symbolic sizes (its kernels launched from Inductor's C++ wrapper; prompts of the
example's shape, the shape build() is told to expect, in a static graph of their own under a CUDA graph: launching
a prompt pass's 130 kernels one by one is a third of what it takes), and the decoding
steps one at a time in one Inductor graph under CUDA graphs whose inputs are all tensors at static addresses (the
last tokens, which rows run, the tokens of every step, the step's number, the stop set): a step is a replay with
nothing copied in or out, the result is read from those tensors once at the end, and the one thing the loop reads
from the data (how many sequences still run) is read one step late, so the GPU does not wait for the host.

The stock loop computes only the sequences that still run. The step says which rows those are
(reusable::running_rows), and graph passes of this side (reusable.decode_kernels, reusable.graph_passes; each
operator falls back to PyTorch's own operators for inputs its kernel does not cover) swap in kernels that leave the
other rows out:
- SingleQueryAttentionPass (pre-grad): scaled_dot_product_attention with one query position over the static cache,
  together with the two index_copy_ calls that write the step's key and value into the cache and the bias of the
  projection that made query, key and value, becomes one launch (attention_step).
- AddNormPass (pre-grad): layer_norm(addmm(bias, x, W) + residual) becomes mm and one launch that adds bias and
  residual and normalizes (add_norm); the cache's position counter advances in that launch too.
- RowsArgmaxPass (pre-grad): the choice of the next token (argmax over the vocabulary) becomes rows_argmax, a block
  per row that requests 16 elements at once (a thread that reads one element after the other waits per element).
- RunningRowsPass (pre-grad): gives those operators the mask of the rows that run.
- AddmmToMm (post-grad): what addmm is left becomes mm + bias.
The step is compiled twice. While more than 10 sequences ran at the last count the products are the library's
(cuBLAS takes the same time for 16 rows as for one); with 10 or fewer (nine tenths of the steps of a batch of 16:
most sequences end early) a second graph is called in which RowsLinearPass has turned the products into rows_linear,
a kernel that computes the running rows only and is then bound by reading the weight (a layer's four products,
each weight read from memory: 23.5 us with one row running, 30 with four; cuBLAS 50), and LinearArgmaxPass the
vocabulary's product and the argmax behind it into rows_linear_argmax, which computes the running rows only and
stores no logits (57 to 71 us with one to six rows running; cuBLAS and the argmax 95). In situ a threshold of 8
gave 11,270 new tokens/s where 6 gave 11,007.

Eighth climb: add_norm and rows_linear have variants that read four elements a load where the memory is 16-byte
aligned (add_norm4: a quarter of the warps; rows_linear4: a thread has four columns and requests its weights once,
for every group of running rows), chosen by the operators themselves; a step's bookkeeping (the chosen tokens
into the loop's state, which rows run on, the count) is one operator, reusable::record_step (GreedyLoop(record=True)),
instead of six small Triton kernels; attention_step requests what it reads of the cache before its first barrier;
and since rows_linear4 is level with or ahead of the library's products up to 16 rows (a step's 24 products at 12 /
16 rows running: 261 / 317 us; cuBLAS with its bias and GELU kernels about 310), the first step graph (more than 10
rows running) has RowsLinearPass too, with the hint that most rows run (rows_linear4 then requests four rows of x
before it multiplies: 286 against 311 us for a step's products at 16 rows, but 126 against 119 at one row): the two
graphs differ in that and in the vocabulary's product (cuBLAS and rows_argmax above 10 rows, rows_linear_argmax
below; with rows_linear_argmax at every count: 12,190 against 12,368). The kernels request what they read whether or
not a row runs before they read which rows run.
"""
import torch
from reusable.decode_kernels import AddNormPass, LinearArgmaxPass, RowsArgmaxPass, RowsLinearPass, RunningRowsPass, SingleQueryAttentionPass
from reusable.graph_passes import AddmmToMm
from reusable.greedy_loop import GreedyLoop
from reusable.lean_cudagraph import LeanReplayPolicy


def build(model, example_inputs, generator):
    # Hooks registered on a module after the step was compiled are followed (Dynamo skips these guards by default;
    # they cost nothing measurable here), and a caller that edits the model more than eight times still gets
    # compiled steps.
    torch._dynamo.config.skip_nnmodule_hook_guards = False
    torch._dynamo.config.recompile_limit = 32
    # A step is now short enough for the host's part of a call to show: Dynamo checks the dict tags of the modules
    # under a guarded object first and runs their guards only when one has changed (in situ, three times in turn:
    # 14,040-14,065 new tokens/s against 13,900-14,000 without).
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True
    # Every graph compiled with CUDA graphs here is called by itself, again and again: each gets a CUDA graph of its
    # own (reusable.lean_cudagraph; whatever that does not cover goes through Inductor's CUDA graph trees).
    # (torch.compile's options do not take this setting.)
    torch._inductor.config.cudagraph_policy = LeanReplayPolicy()
    many = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": AddmmToMm(),
            "pre_grad_custom_pass": [SingleQueryAttentionPass(), AddNormPass(), RowsLinearPass(crowded=True), RowsArgmaxPass(), RunningRowsPass()]}
    few = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": AddmmToMm(),
           "pre_grad_custom_pass": [SingleQueryAttentionPass(), AddNormPass(), RowsLinearPass(), LinearArgmaxPass(), RowsArgmaxPass(), RunningRowsPass()]}
    return GreedyLoop(generator, rows=example_inputs[0].shape[0], steps=1, ahead=1, few=10,
                      compile_prefill=lambda f: torch.compile(f, dynamic=True, options={"cpp_wrapper": True}),
                      compile_advance=lambda f: torch.compile(f, dynamic=False, options=many),
                      compile_few=lambda f: torch.compile(f, dynamic=False, options=few),
                      compile_fixed=lambda f: torch.compile(f, dynamic=False, options={"triton.cudagraphs": True}),
                      fixed_shape=example_inputs[0].shape, record=True)
