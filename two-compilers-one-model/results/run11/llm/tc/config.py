"""What is timed for the torch.compile side: build(model, example_inputs, cache) returns the callable of one decode
step.

- torch.compile with the inductor backend and CUDA graphs. The cache's tensors are marked as static addresses by
  transformers' StaticLayer, so their in-place writes are replayed in the graph; here they are declared again with
  guard=True (guarded by identity).
- The output of a CUDA graph lives in memory the next call overwrites, so it is cloned on the way out: the
  caller gets a tensor of its own, as from eager.
- The token ids of a call are copied into a tensor of the callable's own that is declared to stay at its address,
  so the compiled step has no input that moves. Token ids of another shape, dtype or device go through the step
  compiled with the ids as its input (dynamic=False: static shapes for the graph passes below).
- The compiled graph is replayed by reusable.lean_cudagraph (a CUDAGraphPolicy): a CUDA graph of its own per
  compiled function; a call checks that the static inputs are where they were recorded (one call into C++) and
  replays. Inductor's CUDA graph trees, which it replaces for such a graph, end the current path and walk the
  tree from its root on every call; they remain what runs whatever the lean replay does not cover.
- The step function gets a code object of its own, so that a second callable (another cache) keeps its compiled
  entries and guards apart from this one's.
- Inductor graph passes of this side (reusable.small_batch) swap in kernels of its own:
  GroupedAttentionPass: scaled dot product attention becomes a kernel that reads the cache's keys and values
  where they are (the model repeats the 8 key/value heads to 16, two copies of 2 MB per layer and step, before
  cudnn's attention; the kernel indexes the group instead), and every layer shares one mask.
  AttentionStepPass: the decode step's attention over the static cache becomes one launch: the RMS norm and the
  rotary embedding of the query and of the new key, the write of the new key and value rows into the cache (in
  place) and the attention itself (before: three small Inductor kernels and the attention kernel per layer).
  (The softmax's maximum, sum and row weights are made once a block, by its first warp, not in every warp and
  thread: the kernel's time is its instructions. Bit for bit the same.)
  SmallBatchLinearPass: the products x @ W.T of the same x (q, k and v) become one launch of a tensor-core
  kernel that reads the three weights at the same time, silu(x @ gate.T) * (x @ up.T) one launch as well, and
  the other small products a launch each. The vocabulary's projection (8 rows by 151,936 columns) goes to the
  same kernel (max_weight): it is at the memory's bandwidth like cuBLAS's, without the memset and the two gaps
  cuBLAS puts in front of its kernel (about 4 us a step).
  NormResidualPass: the product that ends a block also adds the residual and hands the next RMS norm what it
  needs (the weighted sum and the partial sums of squares), so the norm is no kernel of its own.
  CounterAdvancePass: the update of each layer's cache position (an int64 input of the graph, += 1) is folded
  into the launch of a small product that comes after every reader of the position (28 launches fewer).
  PairPass: the product that ends a block (with its residual and the next norm's sums) and the scaled products
  of the normalized rows behind it (the gated pair of the MLP; the next layer's q, k and v) become ONE launch
  whose blocks run side by side on different multiprocessors: the second product's weights are loaded while the
  first is computed, and its blocks wait for the first's rows on a count in device memory. A product's time was
  not the memory's rate but what one multiprocessor loads, and the first product used 64 of 132. Bit for bit
  the two launches; only where every block of both fits on the device at once.
  QuadPass: the two pair launches of a decoder layer (the product that ends the attention block with the MLP's
  gated product; the MLP's last product with the next attention's q, k and v) become ONE launch in which every
  block works twice: a first-product block computes its lane of h, asks for its lane of the MLP's last weight at
  once and computes it when the gated product is complete; a gated-product block then asks for its part of q, k
  and v. Two pair launches left half the multiprocessors idle while the other half loaded, and the second
  launch's weights were only asked for when the first had ended. Four counts in device memory order the phases;
  bit for bit the two pair launches (a chain of 28 layers' products alone: 18.6 -> 16.6 us a layer).
  While a first-product block waits for the gated product (its lane of the last weight is in its registers by
  then), its threads ask for one byte of every 64-byte line of what the NEXT launches read: the next attention's
  keys, a quarter of its values, a quarter of the next o weight and an eighth of the next gate weight (measured:
  small_batch.QUAD_OPTS, QUAD_TOUCH). Asked for there, the lines cost the launch nothing; asked for when the block
  was through, they held the launch open. Only reads, inside the tensors.
  The count words of the pair and quad kernels are rows of ONE pool a device, made once and never replaced or
  freed (small_batch._sync_words): a recording's words stay its own for the life of the process; when the pool is
  used up, later recordings record the separate launches.
  TouchAheadPass: a pair's first product is through before its second, and its 64 blocks then have nothing to
  do: their threads ask for one byte of every 64-byte line of what the NEXT launches read (two thirds of the
  next product's weight behind the gated pair; the next attention's keys, a quarter of its values, a quarter of
  the next o and an eighth of the next gate weight behind the other; how much is measured, see
  small_batch.TOUCH_SHARE and TOUCH_PARTS),
  so those launches find it in the device's L2 cache. A step reads every weight once, so nothing it reads is in
  that cache otherwise. Only reads.
- Every guard of Dynamo is evaluated on every call (no dict-tag skipping, no source change of the compiler), but
  the graph no longer waits for them: reusable.launch_ahead replays the recording of the step at once and
  evaluates the guards of the compiled entry (Dynamo's own guard manager, in full) while the GPU works; if they
  hold, the entry's code is run and its graph call takes the launch after checking the inputs' addresses; if they
  do not (or the inputs are others), the launch is taken back exactly (reusable.undo_log: the kernels that write
  the cache store the rows they overwrite, and the position's advance is subtracted again) and the call goes the
  ordinary way, through Dynamo.
"""
import torch
from reusable import huge_pages, launch_ahead, lean_cudagraph, rearm, small_batch


def build(model, example_inputs, cache):
    torch._dynamo.config.use_lamba_guard_for_object_aliasing = True
    torch._dynamo.config.recompile_limit = 32
    # Hooks registered on a module after the step was compiled are followed (off by default in Dynamo; under a
    # module the dict-tag check skips these guards with the rest).
    torch._dynamo.config.skip_nnmodule_hook_guards = False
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
    options = {"triton.cudagraphs": True, "post_grad_custom_pre_pass": small_batch.passes(max_weight=1 << 28)}
    # The step takes no input, so there are no shapes to be dynamic about; dynamic=False would patch Dynamo's
    # configuration around every call. The setting it stands for is made once instead.
    torch._dynamo.config.automatic_dynamic_shapes = False
    compiled = torch.compile(step, options=options)
    ahead = launch_ahead.LaunchAhead(step, compiled)
    compiled_general = torch.compile(rearm.own_code(general), dynamic=False, options=options)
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
        out = ahead().clone()
        pages.after_call()
        return out

    fn.ahead = ahead
    return fn
