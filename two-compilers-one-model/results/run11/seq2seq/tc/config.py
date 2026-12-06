"""What is timed for the torch.compile side: build(model, example_inputs, generator) returns the callable that
decodes a batch of prompts.

The stock loop (stock.Greedy) is replaced by reusable.seq2seq_greedy.GreedySeq2Seq over the same generator object.
It returns what the generator returns, for any encoder-decoder model of the library and any settings (read from the
generator at every call), but lays the work out so that torch.compile has graphs of fixed shapes: the library's
StaticCache in place of the cache that grows by a token a step, the batch and the prompts padded to fixed sizes
under the attention mask, ended sequences and the steps past the exit masked, the loop's state in tensors at
static addresses. The encoder, the first step and STEPS further decoding steps are three Inductor graphs under
CUDA graphs; the loop reads from the device once per graph call whether a sequence still runs, one call late
(the next call is already running then). Whatever
the layout does not cover runs the stock loop under torch.compile as before; while a module of the model has a
hook, the generator runs as written (uncompiled), so that the hook sees the calls the stock loop makes."""
import torch
from reusable.seq2seq_greedy import GreedySeq2Seq
from reusable.vector_products import FewRowsMmPass, VectorBmmPass

# Attention with one query position (a decoding step) and the products of a few rows (a step's linear layers: one
# token per sequence) as generated reduction kernels instead of BLAS calls; the product into the vocabulary stays
# the library's. Measured as chains inside one CUDA graph (time per link, the gaps between kernels included):
# 16 x 512 x 512: library 11.3 us (two kernels and the scale), generated 5.1; a feed-forward pair
# (512 -> 2048 -> 512 with its relu): library 38.6 us (five launches), generated 33.2.
PASSES = [VectorBmmPass(), FewRowsMmPass(max_rows=16, max_outputs=1 << 16)]


# The loop: STEPS decoding steps a graph call; AHEAD: the next call is launched before the flag of the one before is
# read; prompts are padded to a multiple of WIDTH tokens, and the graphs for WIDTHS are compiled and recorded when
# the callable is built (prompts cut short or of other lengths must not compile in the middle of the calls).
# WIDTH 8 instead of 16: the encoder and the cross-attention work on the padded width, and it is the fixed part
# of a call that weighs on short calls (check 4: prompts cut to 12 and 20 tokens were at 91% of the pool's
# speed-up with buckets of 16; a prompt of 20 tokens now runs on 24, not 32).
STEPS, AHEAD, WIDTH, WIDTHS = 1, True, 8, (16, 24, 32, 40, 48)
# The cache of the self-attention holds max_new_tokens + STEPS tokens, rounded up to a multiple of NEW_TOKENS: every
# step reads all of it (masked), so no more of it than is needed.
NEW_TOKENS = 1


def build(model, example_inputs, generator):
    def generate(input_ids, attention_mask):
        return generator(input_ids, attention_mask)

    def compile_fn(function):
        return torch.compile(function, dynamic=False, options={"triton.cudagraphs": True, "post_grad_custom_pre_pass": PASSES})

    loop = GreedySeq2Seq(generator, compile_fn, torch.compile(generate), rows=example_inputs[0].shape[0], width=WIDTH, steps=STEPS, ahead=AHEAD, new_tokens=NEW_TOKENS)
    loop.prepare(*example_inputs, widths=WIDTHS)
    return loop
