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
- The parameters of the model and the cache's tensors are declared to stay at their addresses
  (torch._dynamo.mark_static_address(t, guard=True)): each becomes an attribute of the compiled graph, guarded by
  its identity (a parameter also by its dtype, device and shape), instead of an input fetched from the model on
  every call. A weight updated in place is read where it is; a parameter replaced by another one compiles again.
  With that, AOTAutograd's guard on the overlap of the inputs' storages (there because the step writes the cache)
  only has to look at the inputs that are written or can move, not at the 311 parameters (a change in this
  tree's torch/_dynamo/guards.py), and the decoder layers stay skippable by the dict-tag check. The token ids of
  a call are copied into a tensor of the callable's own that is declared the same way, so nothing the compiled
  step reads can move and that guard is not needed at all.
- The compiled graph is replayed by reusable.lean_cudagraph (a CUDAGraphPolicy): a CUDA graph of its own per
  compiled function; a call checks that the static inputs are where they were recorded (one call into C++) and
  replays. Inductor's CUDA graph trees, which it replaces for such a graph, end the current path and walk the
  tree from its root on every call; they remain what runs whatever the lean replay does not cover.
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
from reusable import huge_pages, lean_cudagraph, rearm, small_batch


def build(model, example_inputs, cache):
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True
    torch._dynamo.config.use_lamba_guard_for_object_aliasing = True
    torch._dynamo.config.recompile_limit = 32
    # Hooks registered on a module after the step was compiled are followed (off by default in Dynamo; under a
    # module the dict-tag check skips these guards with the rest).
    torch._dynamo.config.skip_nnmodule_hook_guards = False
    # The metadata of the tensors declared below (dtype, device, shape, requires_grad, dispatch keys) is checked
    # by one guard for all of them, in one compiled loop over the tensors, instead of tensor by tensor under every
    # decoder layer on every call (a setting of this tree's torch/_dynamo: guards.py).
    torch._dynamo.config.bulk_guard_static_address_tensors = True
    # Plain objects and modules are guarded as nn.Modules are (another setting of this tree's guards.py): an
    # attribute that the generic lookup reads from the instance dict (or, for a constant, from a class's dict) is
    # guarded there, and the dict-tag check skips everything below such an object while its dicts are unwritten:
    # here the 28 layers of the static cache and the library modules whose functions the step calls.
    torch._dynamo.config.guard_plain_objects_using_dict_tags = True
    # Two sources that are one object (the configuration every attention module holds is the model's) are guarded
    # by that object's identity on both sides: two leaf guards under the dict tags instead of a Python function
    # that walks to both on every call. (A model whose shared configuration object is replaced compiles again.)
    torch._dynamo.config.guard_object_aliasing_by_identity = True

    for p in model.parameters():
        torch._dynamo.mark_static_address(p, guard=True)
    for b in model.buffers():
        torch._dynamo.mark_static_address(b, guard=True)
    for layer in cache.layers:
        for t in vars(layer).values():
            # the tensors the cache itself has marked as static addresses
            if isinstance(t, torch.Tensor) and getattr(t, "_dynamo_static_input_type", None) is not None:
                torch._dynamo.mark_static_address(t, guard=True)

    def general(input_ids):
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

    # The token ids of a call are copied into a tensor of this callable's own that stays at its address, so the
    # compiled step has no input that can move (and needs no guard on how its inputs overlap the cache it writes).
    # Token ids of another shape, dtype or device go through the step compiled with the ids as its input.
    held = example_inputs[0].clone()
    torch._dynamo.mark_static_address(held, guard=True)

    def step():
        return model(input_ids=held, past_key_values=cache, use_cache=True).logits[:, -1]

    step = rearm.own_code(step)
    # (torch.compile's options do not take this setting: its declared type is a string)
    torch._inductor.config.cudagraph_policy = lean_cudagraph.LeanReplayPolicy()
    options = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": small_batch.passes()}
    # The step takes no input, so there are no shapes to be dynamic about; dynamic=False would patch Dynamo's
    # configuration around every call. The setting it stands for is made once instead.
    torch._dynamo.config.automatic_dynamic_shapes = False
    compiled = torch.compile(step, options=options)
    compiled_general = torch.compile(rearm.own_code(general), dynamic=False, options=options)
    # (a quarter of the roots: the model's modules are fewer than half of them now that the cache's layers and
    # the library's modules are roots too, and model.train() loses the modules' at once)
    watch = rearm.Watch(step.__code__, share=4)
    # Behind the 16th call (the step is compiled and recorded by then) the process's heap is put into transparent
    # huge pages, once (reusable.huge_pages: madvise). Before the graph is launched, the guards and the check of
    # the static inputs' addresses read a few thousand small objects scattered over the heap (modules, dicts, 396
    # tensors); with 4 KB pages much of that time is misses of the address translation cache. Nothing computed
    # depends on it.
    pages = huge_pages.Once(after=16)

    shape, dtype, device = held.shape, held.dtype, held.device

    def fn(input_ids):
        if input_ids.shape != shape or input_ids.dtype != dtype or input_ids.device != device:
            return compiled_general(input_ids).clone()
        held.copy_(input_ids)
        out = compiled().clone()
        watch.after_call()
        pages.after_call()
        return out

    return fn
