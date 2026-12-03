"""What is timed for the torch.vm side: build(model, example_inputs, generator) returns the callable that decodes
a batch of prompts. The recipe for greedy decoding with early exit that ships in the package's library
(`torch.vm.library.greedy_decode`: a loop driver over a static cache with finished sequences masked, 8 steps a
region run, the next run queued before the exit of the run before is read; the model's plain forward with a
layer's keys and values in one tensor; ONE compiled step for every number of sequences still running), with
these pieces of this tree's `reusable` package and of the library:

- `reusable.cache_write.fuse_cache_writes`: the product that makes a layer's queries, keys and values stores the
  new keys and values into the cache's slot itself (the library's product kernel with the stores added), so the
  copy into the cache is no launch of its own: 6 launches a step fewer.

- `reusable.prompt_split`: the prompt chunk that chooses the first token is two region runs (the embeddings and
  the first block, a short recorded graph the device gets at once; then the other blocks and the head, which
  the host enters while the device runs the first), and its last block is computed for the one position whose
  logits are wanted (the other positions' keys and values still go to the cache).

- `reusable.prompt_front`: where the prompt is one chunk, that chunk attends over a FRONT of the cache (views of
  the first 32 slots of the layers' tensors, with the layers' own counters) and not over all 136 slots: a quarter
  of the scores, the softmax and the weighted sums, the same keys and values in the same memory.

- `reusable.tail_run.Greedy(steps_per_run=9, spare_steps=2, tails=(2,))`: a run of the step function is 7 steps
  whose exit is read while 2 more steps run behind it (two variants of the step region, 7 steps and 2), where
  the library's driver queues a whole run before it reads the exit of the run before: a batch that ends early
  pays for about 5 steps nobody needs, not 11.5, and the 47 steps of a full call are 5 x (7 + 2) + 2 with none.
  `first_for_few=True`: the prompt's last chunk chooses the first token for a few prompts too.

- the library's `one_cuda_graph` as the lowering (in the place of `vm.passes.Inductor` with Inductor's tree of
  CUDA graphs): every region here reads its weights and writes the loop's state among its constants, which one
  recorded graph bound to them does in place.

It follows the original generator (the model, the stop tokens, `max_new_tokens` and `pad_id` are read from it on
every call) and warms itself up on the example."""
import torch
from torch.vm.library import greedy_decode, one_cuda_graph, rows

from reusable import cache_write, prompt_front


def build(model, example_inputs, generator):
    example = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
    driver = prompt_front.Greedy(
        follow=generator,
        tails=(2,),
        spare_steps=2,
        first_for_few=True,
        decoder=prompt_front.Gpt2(joint_cache=True),
        running_rows="mask",
        row_buckets=(16,),
        steps_per_run=9,
        ahead=True,
        first_from_prompt=True,
    )
    listed = []
    for one in greedy_decode.passes():
        if isinstance(one, torch.vm.passes.Inductor):
            one = one_cuda_graph.one_cuda_graph()
        listed.append(one)
        if isinstance(one, rows.Kernels):
            listed.append(cache_write.fuse_cache_writes)
    made = greedy_decode.Generator(driver, tuple(listed))
    greedy_decode._warm(made, example, 12)
    # A few prompts of two chunks too: their chunks and their first step take the regions that the library's
    # warm-up meets least, and a region's graph is recorded at its second lowered run.
    few = torch.cat([example, example], 1)[: max(1, example.shape[0] // 3), : example.shape[1] * 3 // 2 + 2]
    with torch.no_grad():
        for _ in range(8):
            made(few)
    return made
