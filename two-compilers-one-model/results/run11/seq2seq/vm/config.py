"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts.

The loop is `reusable.seq2seq_greedy.Greedy`: greedy decoding with early exit for an encoder-decoder model of the
transformers library as a loop over tensors of fixed size (the batch padded to 16 rows and the prompts' width to
32, 48, 64, ...; a self-attention cache of fixed size written in place; the loop's state in tensors; 8 steps a
call of the step function with the count of running rows read once behind them, and 2 steps a call once at most
2 rows still run, so that fewer steps are made behind the last row's end). Its step is the model's own forward
for any model of the library with static-cache support, and for the T5 classes the same step as one function
over the model's own submodules, which torch.vm takes as ONE region of 8 steps. It follows the original
generator: the model, the stop tokens, `max_new_tokens` and `pad_id` are read from it on every call, and every
weight where it is when a step runs.

The pass list is the package's default passes, then two block passes of `reusable`, then weights read in place
and the library's lowering to ONE CUDA graph per region (Inductor compiles the graph; a region call is one
replay); in front of it `vm.passes.Skip` for the driver's two functions whose tensors have the caller's sizes
(the copy of a batch into the bucket and of the results out of it: a dozen small operators that would be traced
again for every prompt width and batch size):
- `bias_attention.fuse_bias_attention()`: each attention of one query position per row whose scores get a float
  tensor added (T5's position bias, the padding of the prompt) is one launch of a CUDA kernel that computes only
  the rows that still run (the driver declares its tensor of running rows: `running_rows="mask"`);
- `few_row_products.few_row_products(...)`: each product of the 16 rows with a weight of at most 262,144 elements
  (and of a narrowing layer's weight up to 1,048,576) is one batched matrix-times-vector launch (4.1 us) in the
  place of a split product and its reduction (7 us); the three products of a self-attention's input with its
  query, key and value weights are one product with a stack of the three, which the graph makes once a run from
  the weights where they are (8.4 us a step in the place of 3 x 4.1).
"""
import torch
from torch.vm.library import one_cuda_graph
from reusable import bias_attention, few_row_products, seq2seq_greedy


def build(model, example_inputs, generator):
    vm = torch.vm
    driver = seq2seq_greedy.Greedy(
        follow=generator, steps_per_run=8, tail_steps=2, tail_rows=2, running_rows="mask", width_bucket=16, width_floor=32
    )

    def generate(input_ids, attention_mask):
        return driver(input_ids, attention_mask)

    with torch.no_grad():
        driver(*example_inputs)  # the bucket's tensors exist before the first compiled call
    passes = (
        vm.passes.Skip(*seq2seq_greedy.HOST),
        *vm.DEFAULT_PASSES,
        bias_attention.fuse_bias_attention(),
        few_row_products.few_row_products(narrowing_elements=1048576, stacked_elements=1048576),
        vm.passes.static_parameters,
        one_cuda_graph.one_cuda_graph(),
    )
    return vm(generate, passes=passes)
