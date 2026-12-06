"""An Inductor graph pass (post-grad, before Inductor's own passes): a batched matrix product in which one side
is a single vector per batch entry is written as a broadcast multiplication and a sum.

    bmm(a [B, 1, M], b [B, M, P])  ->  (a.unsqueeze(-1) * b.unsqueeze(1)).sum(2)        [B, 1, P]
    bmm(a [B, L, M], b [B, M, 1])  ->  the same expression                              [B, L, 1]

This is the decomposition Inductor itself has for aten.bmm under `coordinate_descent_tuning` (torch/_inductor/
decomposition.py), applied here without that option's tuning of every kernel by timing. Why: such a product is
what attention with ONE query position is (the scores q . K and the weighted sum of V in a decoding step with a
key-value cache). As aten.bmm it is a call into the BLAS library, which Inductor cannot fuse with anything: the
operands are first written out contiguously by kernels of their own (the keys transposed and scaled: a copy of the
whole cache per attention and step) and the result is read by the next kernel. As a multiplication and a sum it is
one generated reduction kernel that reads its operands where they are, with the pointwise work in front of it
fused in.

The pass matches narrowly: aten.bmm.default on two floating-point tensors of the same dtype with static shapes on a
device of DEVICES (CUDA unless told otherwise), where the left operand has one row or the right operand one column; everything else is left as it
is. `rewritten` counts the sites of the last graph."""
import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

aten = torch.ops.aten

__all__ = ["VectorBmmPass", "FewRowsMmPass"]


def _static(shape):
    return all(type(s) is int for s in shape)


class VectorBmmPass(CustomGraphPass):
    def __init__(self, devices=("cuda",)):
        self.devices = tuple(devices)  # the device types whose products are rewritten
        self.rewritten = 0
        self.total = 0

    def uuid(self):
        return get_hash_for_files((__file__,), repr(self.devices))

    def __call__(self, graph):
        self.rewritten = 0
        for node in list(graph.find_nodes(op="call_function", target=aten.bmm.default)):
            if len(node.args) != 2 or node.kwargs:
                continue
            a, b = node.args
            if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
                continue
            va, vb, out = a.meta.get("val"), b.meta.get("val"), node.meta.get("val")
            if not all(isinstance(v, torch.Tensor) for v in (va, vb, out)):
                continue
            if va.dim() != 3 or vb.dim() != 3 or not (_static(va.shape) and _static(vb.shape)):
                continue
            if va.dtype != vb.dtype or not va.dtype.is_floating_point or va.device.type not in self.devices or vb.device != va.device:
                continue
            if va.shape[0] != vb.shape[0] or va.shape[2] != vb.shape[1] or 0 in va.shape or 0 in vb.shape:
                continue
            if va.shape[1] != 1 and vb.shape[2] != 1:
                continue

            def call(target, *args):
                new = graph.call_function(target, args)
                new.meta.update(node.meta)  # the stack trace and the names of the product it stands for
                new.meta["val"] = target(*[x.meta["val"] if isinstance(x, torch.fx.Node) else x for x in args])
                return new

            with graph.inserting_before(node):
                left = call(aten.unsqueeze.default, a, -1)
                right = call(aten.unsqueeze.default, b, 1)
                product = call(aten.mul.Tensor, left, right)
                total = call(aten.sum.dim_IntList, product, [2])
            if total.meta["val"].shape != out.shape or total.meta["val"].dtype != out.dtype:
                raise AssertionError(f"VectorBmmPass: {tuple(total.meta['val'].shape)} for a product of {tuple(out.shape)}")
            node.replace_all_uses_with(total)
            graph.erase_node(node)
            self.rewritten += 1
        self.total += self.rewritten


class FewRowsMmPass(CustomGraphPass):
    """mm(a [N, M], b [M, P]) with FEW rows N (a decoding step: one token per sequence) as a broadcast
    multiplication and a sum, (a.unsqueeze(2) * b.unsqueeze(0)).sum(1): the generalization of Inductor's own
    decomposition of a vector-matrix mm. A product of a few rows is far from what the BLAS library is fast at (it
    takes the time of a launch several times over), and as a generated reduction it can take the pointwise
    work around it into its kernel (the activation behind it, the transposition of the weight in front) and share
    a kernel with the products that read the same rows.

    Matches aten.mm.default on two floating-point matrices of one dtype with static shapes on a device of DEVICES
    with at most MAX_ROWS rows and at most MAX_OUTPUTS elements in the result (a product into a vocabulary stays
    the library's) and, if MAX_WORK is given, at most MAX_WORK multiplications (rows * inner * columns: from some
    size on the library's kernel is the faster one again, however few the rows); addmm(bias, a, b) with
    beta = alpha = 1 the same way, plus the bias. `rewritten` counts the sites of the last graph."""

    def __init__(self, max_rows=16, max_outputs=1 << 16, max_work=None, devices=("cuda",)):
        self.max_rows, self.max_outputs, self.max_work, self.devices = max_rows, max_outputs, max_work, tuple(devices)
        self.rewritten = 0
        self.total = 0

    def uuid(self):
        return get_hash_for_files((__file__,), repr((self.max_rows, self.max_outputs, self.max_work, self.devices)))

    def __call__(self, graph):
        self.rewritten = 0
        nodes = list(graph.find_nodes(op="call_function", target=aten.mm.default)) + list(graph.find_nodes(op="call_function", target=aten.addmm.default))
        for node in nodes:
            if node.target is aten.mm.default:
                if len(node.args) != 2 or node.kwargs:
                    continue
                bias, (a, b) = None, node.args
            else:
                if len(node.args) != 3 or any(node.kwargs.get(name, 1) != 1 for name in ("beta", "alpha")) or set(node.kwargs) - {"beta", "alpha"}:
                    continue
                bias, a, b = node.args
            if not all(isinstance(x, torch.fx.Node) for x in (a, b)) or not (bias is None or isinstance(bias, torch.fx.Node)):
                continue
            va, vb, out = a.meta.get("val"), b.meta.get("val"), node.meta.get("val")
            vbias = None if bias is None else bias.meta.get("val")
            if not all(isinstance(v, torch.Tensor) for v in (va, vb, out)) or not (bias is None or isinstance(vbias, torch.Tensor)):
                continue
            if va.dim() != 2 or vb.dim() != 2 or not (_static(va.shape) and _static(vb.shape) and _static(out.shape)):
                continue
            if va.dtype != vb.dtype or not va.dtype.is_floating_point or va.device.type not in self.devices or vb.device != va.device:
                continue
            if vbias is not None and (vbias.dtype != va.dtype or vbias.device != va.device or not _static(vbias.shape)):
                continue
            if va.shape[1] != vb.shape[0] or 0 in va.shape or 0 in vb.shape:
                continue
            if va.shape[0] > self.max_rows or va.shape[0] * vb.shape[1] > self.max_outputs:
                continue
            if self.max_work is not None and va.shape[0] * va.shape[1] * vb.shape[1] > self.max_work:
                continue

            def call(target, *args):
                new = graph.call_function(target, args)
                new.meta.update(node.meta)
                new.meta["val"] = target(*[x.meta["val"] if isinstance(x, torch.fx.Node) else x for x in args])
                return new

            with graph.inserting_before(node):
                left = call(aten.unsqueeze.default, a, 2)
                right = call(aten.unsqueeze.default, b, 0)
                product = call(aten.mul.Tensor, left, right)
                total = call(aten.sum.dim_IntList, product, [1])
                if bias is not None:
                    total = call(aten.add.Tensor, total, bias)
            if total.meta["val"].shape != out.shape or total.meta["val"].dtype != out.dtype:
                raise AssertionError(f"FewRowsMmPass: {tuple(total.meta['val'].shape)} for a product of {tuple(out.shape)}")
            node.replace_all_uses_with(total)
            graph.erase_node(node)
            self.rewritten += 1
        self.total += self.rewritten
