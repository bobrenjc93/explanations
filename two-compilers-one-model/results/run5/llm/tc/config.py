"""What is timed for the torch.compile side: build(model, example_inputs, cache) returns the callable of one decode
step.

- torch.compile with the inductor backend and CUDA graphs. The cache's tensors are marked as static addresses by
  transformers' StaticLayer, so their in-place writes are replayed in the graph.
- The output of a CUDA graph lives in memory the next call overwrites, so it is cloned on the way out: the
  caller gets a tensor of its own, as from eager.
- dynamic=False: another batch size gets a graph of its own with static shapes, instead of one graph with symbolic
  sizes that would then also serve the first shape (the graph pass below wants static shapes).
- Dynamo's recursive dict-tag check: the guards below an nn.Module are skipped while the version tags of its
  dicts are unchanged (any attribute assignment changes them). With the aliasing guards (one config object held
  by many modules) at the root (use_lamba_guard_for_object_aliasing) and super().method found through the class's
  dict (a change in this tree's torch/_dynamo/variables/misc.py), each decoder layer is skipped as a whole.
- The step function gets a code object of its own, so that a second callable (another cache) keeps its compiled
  entries and guards apart from this one's; and reusable.rearm.Watch compiles the step again (from the compile
  caches) when the dict-tag check was lost for most of the model and the calls go on (model.train() and
  model.eval() write every module's dict: every guard would be evaluated on every call from then on).
- Inductor graph passes of this side (reusable.small_batch) swap in kernels of its own:
  GroupedAttentionPass: scaled dot product attention becomes a kernel that reads the cache's keys and values
  where they are (the model repeats the 8 key/value heads to 16, two copies of 2 MB per layer and step, before
  cudnn's attention; the kernel indexes the group instead), and every layer shares one mask.
  AttentionStepPass: the decode step's attention over the static cache becomes one launch: the RMS norm and the
  rotary embedding of the query and of the new key, the write of the new key and value rows into the cache (in
  place) and the attention itself (before: three small Inductor kernels and the attention kernel per layer).
  SmallBatchLinearPass: the products x @ W.T of the same x (q, k and v) become one launch of a tensor-core
  kernel that reads the three weights at the same time, silu(x @ gate.T) * (x @ up.T) one launch as well, and
  the other small products a launch each; the vocabulary's projection stays with cuBLAS.
  CounterAdvancePass: the update of each layer's cache position (an int64 input of the graph, += 1) is folded
  into the launch of a small product that comes after every reader of the position (28 launches fewer).
"""
import torch
from reusable import rearm, small_batch


def build(model, example_inputs, cache):
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True
    torch._dynamo.config.use_lamba_guard_for_object_aliasing = True
    torch._dynamo.config.recompile_limit = 32

    def step(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    step = rearm.own_code(step)
    options = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": small_batch.passes()}
    compiled = torch.compile(step, dynamic=False, options=options)
    watch = rearm.Watch(step.__code__)

    def fn(input_ids):
        out = compiled(input_ids).clone()
        watch.after_call()
        return out

    return fn
