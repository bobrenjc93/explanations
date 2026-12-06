"""A block pass for the products of a layer when the batch is a few rows: each ``mm(x, t(w))`` of an ``x`` of at
most 16 rows with a weight of at most 262,144 elements (what ``nn.Linear`` is in a region's graph) is asked for
as ONE batched product of the weight with each row. The products are the same; they are added up in another
order (the last bits may differ).

A decode step of a small model is a few rows times one weight after the other, and each such product is a
library call that nothing is fused with. For ``x`` [rows, K] and ``w`` [N, K] the library's ``mm(x, t(w))`` takes
a kernel that splits K and a second launch that adds the parts up; the batched form is one launch of the
library's matrix-times-vector kernel. Measured inside a CUDA graph on an H100 (float32, 16 rows; microseconds
a product):

    K, N            mm(x, t(w))   t(mm(w, t(x)))   bmm(expand(w, [rows, N, K]), x[:, :, None])
    512, 512           6.5            6.6                4.1
    512, 2048          8.4            7.7               11.7
    2048, 512         14.2            9.4               11.2
    512, 32128        39.7           36.7              337.6

``few_row_products()`` writes each such product as the batched one (the weight handed in once per row, as a
view) where the weight has at most ``batched_elements`` elements: it is read once per row, which is cheap only
while it stays in the device's cache. The weight is read where it is: nothing is kept of it. The middle column
is not used: its result is a transposed tensor, and in a decode step of t5-small the operators behind it (a
normalization, an argmax over 32,128 columns) lost on that layout what the product had gained (the argmax took
111 us in the place of 7). What stays as it is: a product with a larger weight, one whose shapes the graph does
not show, of more than ``max_rows`` rows, of another dtype than a real floating point one or not on a CUDA
device (the forms were measured there), and one whose result an operator of the graph writes in place.

``few_row_products(stacked_elements=N)`` also takes the products of ONE ``x`` with several weights the graph is
handed (the query, key and value projections of a self-attention) as one product: the weights are stacked by a
``cat`` in the graph, once for all the places of the graph that multiply by them (the steps of a run), and each
place is one ``mm`` of ``x`` with the stack, of which the layers' results are slices. The stack is made again
at every run of the graph, from the weights where they are then: nothing is kept of them between runs. Measured
(three weights of 512 x 512, 16 rows): 8.4 us against 3 x 4.1 for the batched form and 3 x 6.5 as written.
"""
from typing import Any

import torch
import torch.fx
from torch.vm._graph import note


__all__ = ["few_row_products"]

_CUDA_ONLY = True  # the forms were measured on a CUDA device; a test of the rewrite itself may take them on another


def _known(node: Any) -> Any:
    known = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if isinstance(known, torch.Tensor) and all(type(s) is int for s in known.shape):
        return known
    return None


def _turned(node: Any) -> Any:
    """The matrix behind ``node`` where ``node`` is its transpose, else None."""
    aten = torch.ops.aten
    if not isinstance(node, torch.fx.Node) or node.op != "call_function" or node.kwargs:
        return None
    if node.target is aten.t.default and len(node.args) == 1:
        return node.args[0]
    if node.target is aten.transpose.int and len(node.args) == 3 and sorted(a % 2 for a in node.args[1:]) == [0, 1]:
        return node.args[0]
    if node.target is aten.permute.default and len(node.args) == 2 and [a % 2 for a in node.args[1]] == [1, 0]:
        return node.args[0]
    return None


class few_row_products:
    """See the module. ``max_rows``: a product of more rows stays (1 to 64; 16); ``batched_elements``: a weight
    of more elements stays as it is (0: every product stays; 262,144); ``narrowing_elements``: a weight [N, K]
    with N below K (a layer that narrows) takes the batched form up to this many elements (0: as the others;
    measured for K = 2048, N = 512: 11.2 us against 14.2); ``stacked_elements``: the products of one ``x`` with
    several weights are one product with their stack where the stack has at most this many elements (0:
    never)."""

    def __init__(self, *, max_rows: int = 16, batched_elements: int = 262144, narrowing_elements: int = 0, stacked_elements: int = 0) -> None:
        if type(max_rows) is not int or not 1 <= max_rows <= 64:
            raise ValueError(f"max_rows is a whole number from 1 to 64; got {max_rows!r}")
        for name, value in (("batched_elements", batched_elements), ("narrowing_elements", narrowing_elements), ("stacked_elements", stacked_elements)):
            if type(value) is not int or not 0 <= value <= 1 << 24:
                raise ValueError(f"{name} is a whole number from 0 to {1 << 24}; got {value!r}")
        self.max_rows, self.batched_elements, self.narrowing_elements = max_rows, batched_elements, narrowing_elements
        self.stacked_elements = stacked_elements

    def __repr__(self) -> str:
        return (
            f"few_row_products(max_rows={self.max_rows}, batched_elements={self.batched_elements}, "
            f"narrowing_elements={self.narrowing_elements}, stacked_elements={self.stacked_elements})"
        )

    def _product(self, node: Any) -> Any:
        """(x, t(w), w, rows, K, N, what the graph knows of the result) where ``node`` is a product of a few rows
        with a transposed weight that may be written another way, else None."""
        aten = torch.ops.aten
        if not isinstance(node, torch.fx.Node) or node.op != "call_function" or node.target is not aten.mm.default:
            return None
        if len(node.args) != 2 or node.kwargs:
            return None
        x, right = node.args
        w = _turned(right)
        if w is None:
            return None
        known_x, known_w, known = _known(x), _known(w), _known(node)
        if known_x is None or known_w is None or known is None:
            return None
        if known_x.dim() != 2 or known_w.dim() != 2 or known_x.shape[1] != known_w.shape[1]:
            return None
        rows, k = known_x.shape
        n = known_w.shape[0]
        if not 1 <= rows <= self.max_rows or k < 1 or n < 1:
            return None
        if _CUDA_ONLY and not (known_x.is_cuda and known_w.is_cuda):
            return None
        if known_x.device != known_w.device or known_x.dtype != known_w.dtype or known_x.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            return None
        if known_x.layout != torch.strided or known_w.layout != torch.strided:
            return None
        if any(isinstance(getattr(u, "target", None), torch._ops.OpOverload) and u.target._schema.is_mutable for u in node.users):
            return None
        return x, right, w, rows, k, n, known

    def _stack(self, gm: torch.fx.GraphModule) -> int:
        """The products of one ``x`` with several weights the graph is handed as one product with their stack;
        how many products were taken."""
        aten = torch.ops.aten
        groups: dict[Any, list[Any]] = {}
        last = None
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                last = node
                continue
            found = self._product(node)
            if found is None or found[2].op != "placeholder":
                continue
            x = found[0]
            same = x  # the views of one tensor to one shape are one ``x``
            if x.op == "call_function" and x.target is aten.view.default and len(x.args) == 2 and not x.kwargs and all(type(d) is int for d in x.args[1]):
                same = (x.args[0], tuple(x.args[1]))
            groups.setdefault(same, []).append((node, *found))
        stacks: dict[Any, torch.fx.Node] = {}
        taken = 0
        for members in groups.values():
            k = members[0][5]
            if len(members) < 2 or last is None or sum(m[6] for m in members) * k > self.stacked_elements:
                continue
            weights = tuple(m[3] for m in members)
            stack = stacks.get(weights)
            if stack is None:
                with gm.graph.inserting_after(last):
                    stack = stacks[weights] = gm.graph.call_function(aten.cat.default, (list(weights), 0))
            first = members[0]
            with gm.graph.inserting_before(first[0]):
                turned = gm.graph.call_function(aten.t.default, (stack,))
                product = gm.graph.call_function(aten.mm.default, (first[1], turned))
            begin = 0
            for node, x, right, w, rows, _, n, known in members:
                with gm.graph.inserting_before(node):
                    piece = gm.graph.call_function(aten.slice.Tensor, (product, 1, begin, begin + n))
                piece.meta["val"] = known
                node.replace_all_uses_with(piece)
                gm.graph.erase_node(node)
                if not right.users:
                    gm.graph.erase_node(right)
                if x is not first[1] and not x.users:
                    gm.graph.erase_node(x)
                begin += n
                taken += 1
        return taken

    def __call__(self, gm: torch.fx.GraphModule, input_types: list[Any]) -> torch.fx.GraphModule:
        aten = torch.ops.aten
        stacked = self._stack(gm) if self.stacked_elements else 0
        batched = 0
        for node in list(gm.graph.nodes):
            found = self._product(node)
            if found is None:
                continue
            x, right, w, rows, k, n, known = found
            if n * k > self.batched_elements and not (n < k and n * k <= self.narrowing_elements):
                continue
            with gm.graph.inserting_before(node):
                wide = gm.graph.call_function(aten.expand.default, (w, [rows, n, k]))
                column = gm.graph.call_function(aten.unsqueeze.default, (x, 2))
                product = gm.graph.call_function(aten.bmm.default, (wide, column))
                new = gm.graph.call_function(aten.view.default, (product, [rows, n]))
                batched += 1
            new.meta["val"] = known
            node.replace_all_uses_with(new)
            gm.graph.erase_node(node)
            if not right.users:
                gm.graph.erase_node(right)
        if batched or stacked:
            gm.graph.lint()
            gm.recompile()
            note(gm, f"few_row_products: {batched} product(s) written as one batched product over the rows, {stacked} taken into a product with a stack of weights")
        return gm
