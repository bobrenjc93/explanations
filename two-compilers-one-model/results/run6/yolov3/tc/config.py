"""torch.compile with the inductor backend and CUDA graphs (what mode="reduce-overhead" turns on).

- The outputs of a CUDA graph live in memory the next call overwrites, so they are cloned on the way out: the
  caller gets tensors of its own, as from eager.
- Dynamo's recursive dict-tag check is on: the guards below an nn.Module are skipped while the version tags of
  its dicts are unchanged (any attribute assignment changes them).
- A cat is not fused into one pointwise kernel when its inputs are long computations (each output element would
  evaluate all of them under masks): the inputs are computed straight into their slices of the result instead.
- dynamic=False: an input of another shape gets a graph of its own (static shapes), instead of one graph with
  symbolic sizes that would then also serve the first shape: Inductor does not use channels-last for graphs with
  symbolic sizes, which makes them a third slower here.
- A custom Inductor graph pass splits large max-pool windows into two one-dimensional pools.
- A custom Inductor graph pass pads the channel counts of half-precision CUDA convolutions that cudnn only has a
  slow kernel for (3 input channels -> 4; an output channel count just below a multiple of 8, like 255 -> 256).
- A custom Inductor graph pass (reusable.cudnn_fused.FuseConvAffineAct) replaces convolution -> eval-mode batch
  norm -> LeakyReLU (-> + shortcut) chains with one fused cuDNN kernel (the custom operator
  reusable::conv_affine_act); scale and shift are computed in the graph from the batch norm's tensors per call.
- Scale and shift of all the batch norms are computed by one kernel per call (reusable::batch_norm_scale_shift).
- The first layer (3x3 on the 3-channel image, where cuDNN has no fast kernel) is computed by a kernel of the fused
  operator's own (reusable.cudnn_fused, DIRECT: the 3x3 patches of 16 pixels against the weight matrix on the
  tensor cores, scale/shift/activation on the float32 sums); the image is then not padded to 4 channels.
- The convolutions' weights are kept in channels-last memory (reusable.cudnn_fused.conv_weights_channels_last:
  module.to(memory_format=torch.channels_last) on each convolution module of the model: same Parameter objects,
  same values), so no weight is copied to that layout per call.
- The compiled function is wrapped in torch._inductor.cudagraph_trees.replay_ahead (a source change of this
  climb): a warm call copies its input and launches the CUDA graph first, and Dynamo's guards, the loading of the
  375 graph inputs and the manager's checks run while the GPU works; the manager skips its own copy and replay
  when it arrives at the node that was launched with the tensors that were copied, and otherwise runs as always.
  With own_outputs=True it also moves what is alive of the graph's outputs out of the graph's pool when the call
  returns (the results, which therefore are not cloned again here, and the grids the detection layers store on
  themselves in every forward, which would otherwise keep the pool in use and forbid the launch ahead).
- triton.cudagraph_outputs_outside (a source change of this climb, in Inductor's scheduler): the kernels that only
  write graph outputs (the detection layers' layout and decode kernels with their concatenation, the grids) are
  scheduled last and run after the CUDA graph, in a partition of their own: the outputs are ordinary allocations
  that belong to the caller, and nothing has to be copied out of the graph's pool.
"""
import operator

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

POINTWISE_CAT = False
SEPARABLE_POOL = True
PAD_CONV_CHANNELS = True
FUSE_CONV = True
FUSE_RESIDUAL = True
CHANNELS_LAST_WEIGHTS = True
REPLAY_AHEAD = True
DIRECT_STEM = True
OUTPUTS_OUTSIDE = True


class SeparableMaxPool(CustomGraphPass):
    """max_pool2d over a kh x kw window is a max over kw of a max over kh (the padding is -inf, and max is exact),
    so a large window is cheaper as two one-dimensional pools: kh + kw taps per output instead of kh * kw.
    Only where the indices are not used, the window has at least 25 taps, dilation is 1 and ceil_mode is off."""

    def uuid(self):
        return get_hash_for_files((__file__,))

    def __call__(self, graph):
        from torch._inductor import inductor_prims

        aten_pool = torch.ops.aten.max_pool2d_with_indices.default
        low_mem_pool = inductor_prims._low_memory_max_pool_with_offsets

        def pair(v, default):
            if v is None or v == []:
                v = default
            if isinstance(v, int):
                v = [v, v]
            v = list(v)
            if len(v) == 1:
                v = v * 2
            return v if len(v) == 2 and all(type(i) is int for i in v) else None

        def one_dim_pool(x, kernel, stride, padding):
            # the low-memory prim is unrolled into a pointwise max for windows of up to 25 taps
            target = low_mem_pool if kernel[0] * kernel[1] <= 25 else aten_pool
            args = (x, kernel, stride, padding, [1, 1], False)
            return graph.call_function(operator.getitem, (graph.call_function(target, args), 0))

        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in (aten_pool, low_mem_pool):
                continue
            users = list(node.users)
            if not users or any(u.op != "call_function" or u.target is not operator.getitem or u.args[1] != 0 for u in users):
                continue
            names = [a.name for a in node.target._schema.arguments]
            given = dict(zip(names, node.args))
            given.update(node.kwargs)
            kernel = pair(given.get("kernel_size"), None)
            if kernel is None or kernel[0] < 2 or kernel[1] < 2 or kernel[0] * kernel[1] < 25:
                continue
            stride = pair(given.get("stride"), kernel)
            padding = pair(given.get("padding", 0), [0, 0])
            dilation = pair(given.get("dilation", 1), [1, 1])
            if stride is None or padding is None or dilation != [1, 1] or given.get("ceil_mode", False) is not False:
                continue
            with graph.inserting_before(node):
                rows = one_dim_pool(given["self"], [kernel[0], 1], [stride[0], 1], [padding[0], 0])
                out = one_dim_pool(rows, [1, kernel[1]], [1, stride[1]], [0, padding[1]])
            for u in users:
                u.replace_all_uses_with(out)
                graph.erase_node(u)
            graph.erase_node(node)


class PadConvChannels(CustomGraphPass):
    """cudnn's channels-last float16/bfloat16 convolutions fall back to a slow kernel for 3 input channels and for
    output channel counts that are not a multiple of 8 (measured on an H100 with work/conv_bench.py: 3 -> 4 inputs
    100 -> 77 us, 255 -> 256 outputs 52 -> 22 us). An RGB input is zero-padded to 4 channels together with the
    weight (the extra products are exact zeros); an output channel count is padded with zero filters, which are
    sliced off again, when that adds at most one eighth more channels. Only for 2-D convolutions that are not
    transposed, with groups == 1, on CUDA, in float16/bfloat16, with static channel counts."""

    def __init__(self, pad_inputs=True):
        self.pad_inputs = pad_inputs

    def uuid(self):
        return (get_hash_for_files((__file__,)), self.pad_inputs)

    def __call__(self, graph):
        aten = torch.ops.aten
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target is not aten.convolution.default or node.kwargs:
                continue
            if len(node.args) != 9:
                continue
            x, w, bias, stride, padding, dilation, transposed, output_padding, groups = node.args
            if transposed or groups != 1 or not isinstance(x, torch.fx.Node) or not isinstance(w, torch.fx.Node):
                continue
            xv, wv = x.meta.get("val"), w.meta.get("val")
            if not isinstance(xv, torch.Tensor) or not isinstance(wv, torch.Tensor) or xv.dim() != 4 or wv.dim() != 4:
                continue
            if not all(type(s) is int for s in (xv.shape[1], *wv.shape)):
                continue
            if xv.device.type != "cuda" or xv.dtype not in (torch.float16, torch.bfloat16) or wv.dtype != xv.dtype:
                continue
            cout, cin = wv.shape[0], wv.shape[1]
            pad_in = 1 if cin == 3 and self.pad_inputs else 0
            pad_out = (-cout) % 8
            if pad_out * 8 > cout:
                pad_out = 0
            if not pad_in and not pad_out:
                continue
            with graph.inserting_before(node):
                new_x, new_w, new_bias = x, w, bias
                if pad_in:
                    # The padded copy is made in channels-last order (permute, pad the last dimension, permute
                    # back): one kernel writes it in the memory layout the convolution takes it in.
                    nhwc = graph.call_function(aten.permute.default, (x, [0, 2, 3, 1]))
                    padded = graph.call_function(aten.constant_pad_nd.default, (nhwc, [0, pad_in], 0.0))
                    new_x = graph.call_function(aten.permute.default, (padded, [0, 3, 1, 2]))
                    new_w = graph.call_function(aten.constant_pad_nd.default, (w, [0, 0, 0, 0, 0, pad_in], 0.0))
                if pad_out:
                    new_w = graph.call_function(aten.constant_pad_nd.default, (new_w, [0, 0, 0, 0, 0, 0, 0, pad_out], 0.0))
                    if bias is not None:
                        new_bias = graph.call_function(aten.constant_pad_nd.default, (bias, [0, pad_out], 0.0))
                args = (new_x, new_w, new_bias, stride, padding, dilation, transposed, output_padding, groups)
                out = graph.call_function(aten.convolution.default, args)
                if pad_out:
                    out = graph.call_function(aten.slice.Tensor, (out, 1, 0, cout))
                else:  # the same value as the node it replaces: later passes find its metadata
                    out.meta.update(node.meta)
            node.replace_all_uses_with(out)
            graph.erase_node(node)


def _own(out):
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, (list, tuple)):
        return type(out)(_own(o) for o in out)
    if isinstance(out, dict):
        return {k: _own(v) for k, v in out.items()}
    return out


def build(model, example_inputs):
    if CHANNELS_LAST_WEIGHTS:
        # The convolutions' weights in channels-last memory (the layout cudnn runs them in): the same Parameter
        # objects with the same values, so the caller's updates are followed as before; without it the compiled
        # code copies every 3x3 convolution weight to channels-last on every call.
        from reusable.cudnn_fused import conv_weights_channels_last

        conv_weights_channels_last(model)
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True
    torch._dynamo.config.recompile_limit = 16  # every input shape is a graph of its own (dynamic=False)
    options = {"triton.cudagraphs": True}
    if not POINTWISE_CAT:
        options["max_complex_pointwise_cat_inputs"] = 0
    if OUTPUTS_OUTSIDE:
        # The kernels that only write the outputs (the detection layers' decode and layout kernels, the grids) run
        # after the CUDA graph, into ordinary memory that belongs to the caller: nothing is copied out of the pool.
        options["triton.cudagraph_outputs_outside"] = True
    # With the fused operator's own first-layer kernel (reusable.cudnn_fused, DIRECT) the image is not padded to 4
    # channels: that kernel reads it as it is.
    passes = ([SeparableMaxPool()] if SEPARABLE_POOL else []) + ([PadConvChannels(pad_inputs=not (DIRECT_STEM and FUSE_CONV))] if PAD_CONV_CHANNELS else [])
    if FUSE_CONV:
        from reusable.cudnn_fused import FuseConvAffineAct

        passes.append(FuseConvAffineAct(residual=FUSE_RESIDUAL))
    if passes:
        options["post_grad_custom_pre_pass"] = passes

    def call(*args, **kwargs):
        return model(*args, **kwargs)

    compiled = torch.compile(call, dynamic=False, options=options)
    if REPLAY_AHEAD:
        # A warm call launches its CUDA graph before Dynamo's guards and the manager's checks run, and those
        # then run while the GPU works (torch._inductor.cudagraph_trees.ReplayAhead says when that is sound).
        from torch._inductor.cudagraph_trees import replay_ahead

        compiled = replay_ahead(compiled, own_outputs=True)

        def fn(*args, **kwargs):
            # own_outputs: when the call returns, the outputs that are alive (the results, and the grids the
            # detection layers store on themselves in forward) have been moved out of the CUDA graph's pool;
            # after a recording or warm-up call they have not, and the results are cloned as before.
            out = compiled(*args, **kwargs)
            return out if compiled.outputs_owned else _own(out)

    else:

        def fn(*args, **kwargs):
            return _own(compiled(*args, **kwargs))

    fn.compiled = compiled
    return fn
