"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. The decoding loop is `reusable.static_greedy.StaticGreedy` over the original generator (it
reads the model, the stop tokens, `max_new_tokens` and `pad_id` from it on every call): the batch does not shrink
(finished rows are masked), the cache is the library's StaticCache, sizes are padded to buckets (rows to 8, 16,
...; prompt lengths and new tokens to 64) and the loop's state is in tensors, so every step has the same shapes;
4 tokens are made between two reads of whether a sequence is still running. The prompts go through the model's
blocks 32 positions at a time, as many chunks as the longest prompt needs, and the head runs once, on the last
prompt position (`reusable.plain_gpt2.gpt2_hidden` / `gpt2_head`: the same submodules in the same order as the
model's forward, without the output dataclasses and decorators; `gpt2_logits` for the steps). The whole runs
under torch.vm's fast list; Inductor compiles the regions of 40 operators and more (a chunk of the prompts, the
first tokens, the steps) and runs each as one CUDA graph that reads and writes the weights, the cache and the
loop's state where they are. `vm.passes.split_addmm` writes each addmm of a region as mm and add, so the bias add
is fused into the kernel that reads the sum, and `reusable.decode_passes.row_times_matrix` writes each bmm of one
row per batch entry (the two products of an attention with one query position) as the sum it is.
build() calls the function before it hands it out: with the example (the engine makes its regions from the 24th
call on), then with a prompt of two chunks and with a batch of 8 rows, so that the regions of both row buckets
exist before a caller's first batch of a few prompts or of longer ones."""
import torch
from reusable.decode_passes import row_times_matrix
from reusable.plain_gpt2 import gpt2_head, gpt2_hidden, gpt2_logits
from reusable.static_greedy import StaticGreedy

vm = torch.vm
ROWS, CHUNK = 8, 32


def build(model, example_inputs, generator):
    decode = StaticGreedy(generator, forward=gpt2_logits, hidden=gpt2_hidden, head=gpt2_head, prompt_chunk=CHUNK, steps_per_check=4, row_bucket=ROWS)

    def generate(prompts):
        return decode(prompts)

    passes = (*vm.DEFAULT_PASSES, vm.passes.split_addmm, row_times_matrix, vm.passes.static_parameters, vm.passes.Inductor({"triton.cudagraphs": True}, min_operators=40))
    fn = torch.vm(generate, passes=passes)
    example = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
    longer = torch.cat([example, example], 1)[:, :CHUNK + 1]
    with torch.no_grad():
        for _ in range(40):
            fn(example)
        for other in (longer, example[:ROWS], longer[:ROWS]):
            for _ in range(4):
                fn(other)
    return fn
