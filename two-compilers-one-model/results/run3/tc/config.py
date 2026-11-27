"""torch.compile with the inductor backend and CUDA graphs (what mode="reduce-overhead" turns on).

- The outputs of a CUDA graph live in memory the next call overwrites, so they are cloned on the way out: the
  caller gets tensors of its own, as from eager.
- Dynamo's recursive dict-tag check is on: the guards below an nn.Module are skipped while the version tags of
  its dicts are unchanged (any attribute assignment changes them).
- A cat is not fused into one pointwise kernel when its inputs are long computations (each output element would
  evaluate all of them under masks): the inputs are computed straight into their slices of the result instead.
- A custom Inductor graph pass splits large max-pool windows into two one-dimensional pools.
"""
import operator

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

POINTWISE_CAT = False
SEPARABLE_POOL = True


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


def _own(out):
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, (list, tuple)):
        return type(out)(_own(o) for o in out)
    if isinstance(out, dict):
        return {k: _own(v) for k, v in out.items()}
    return out


def build(model, example_inputs):
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True
    options = {"triton.cudagraphs": True}
    if not POINTWISE_CAT:
        options["max_complex_pointwise_cat_inputs"] = 0
    if SEPARABLE_POOL:
        options["post_grad_custom_pre_pass"] = SeparableMaxPool()

    def call(*args, **kwargs):
        return model(*args, **kwargs)

    compiled = torch.compile(call, options=options)

    def fn(*args, **kwargs):
        return _own(compiled(*args, **kwargs))

    return fn
