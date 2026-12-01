"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. The decoding loop is `reusable.static_greedy.StaticGreedy` over the original generator (it
reads the model, the stop tokens, `max_new_tokens` and `pad_id` from it on every call): the batch does not shrink
(finished rows are masked), the cache is the library's StaticCache, sizes are padded to buckets and the loop's
state is in tensors, so every step has the same shapes; 4 step(s) are one region, and whether a sequence is
still running is read once per region. The model's forward is called through `reusable.plain_gpt2.gpt2_logits`
(the same submodules in the same order, without the output dataclasses and decorators). The whole runs under
torch.vm's fast list; Inductor compiles the regions of 40 operators and more (the prompt pass, the steps) and
runs each as one CUDA graph that reads and writes the weights, the cache and the loop's state where they are. `vm.passes.split_addmm` writes each addmm of a region as mm and add, so the bias add is fused into
the kernel that reads the sum, and `reusable.decode_passes.row_times_matrix` writes each bmm of one row per batch
entry (the two products of an attention with one query position) as the sum it is: one kernel of Inductor's with
what is in front of it fused in, in the place of a library call per product."""
import torch
from reusable.decode_passes import row_times_matrix
from reusable.plain_gpt2 import gpt2_logits
from reusable.static_greedy import StaticGreedy

vm = torch.vm


def build(model, example_inputs, generator):
    decode = StaticGreedy(generator, forward=gpt2_logits, steps_per_check=4)

    def generate(prompts):
        return decode(prompts)

    passes = (*vm.DEFAULT_PASSES, vm.passes.split_addmm, row_times_matrix, vm.passes.static_parameters, vm.passes.Inductor({"triton.cudagraphs": True}, min_operators=40))
    return torch.vm(generate, passes=passes)
