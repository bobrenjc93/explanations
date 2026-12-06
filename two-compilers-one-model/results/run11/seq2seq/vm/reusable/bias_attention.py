"""An attention with one query position over a key-value cache of fixed size, with an ADDITIVE float mask (a
relative position bias, a padding mask, or both in one tensor): one launch, and the block pass that puts it in.

A decode step's attention is one query position per row and head against every slot of a cache. As PyTorch's
operators (``scaled_dot_product_attention`` with a float ``attn_mask``) it is two batched products of one-row
matrices with a scaled copy of the query and of all the keys in front of them and the softmax between them: eight
launches in a compiler's CUDA graph. ``torch.vm.library.rows_attention`` is the kernel for the form with a bool
mask; models with a position bias in the scores (the T5 classes) add a float tensor instead, which this module's
kernel takes:

    from reusable import bias_attention
    out = bias_attention.attention(query, keys, values, added, scale, safe, running)

``query`` [rows, heads, 1, D], ``keys`` and ``values`` [rows, heads, slots, D], ``added`` float32 [rows or 1,
heads or 1, 1, slots], ``scale`` the factor of the scores, ``running`` [rows] bool or None (every row). The result
is ``softmax(scale * query @ keys^T + added) @ values``, [rows, heads, 1, D]; a row that does not run gets zero.
A slot whose ``added`` is at or below ``CUT`` (-1e30: what a library puts where a position is not attended to,
``finfo.min`` or ``-inf``) has ``added`` as its score and its key is not read: the same score as the operators'
for every finite key (the product is far below the last bit of such a number), so a (row, head) with no slot
above the cut gets what the operators give it too (equal weights over the slots for ``finfo.min``; zeros or NaN
for ``-inf``, by ``safe``). What such a slot holds is not looked at: a key there that is not finite does not
reach the result, where the operators would carry it on.

``fuse_bias_attention()`` is the block pass: it finds that attention in a region's graph (the form
``scaled_dot_product_attention`` has as its own operators) and puts the kernel in where the kernel gives what
the operators gave on a run of the graph on copies (``torch.vm.library._rows.checked_on_copies``); where the
region has a mask of running rows declared to ``torch.vm.library.rows`` among its constants and no row that does
not run is read (``rows_unread.reads``), the kernel is handed the mask.

The kernel is float32, CUDA, for at most 16 rows, up to 8192 slots and D up to 1024 (it is the kernel of
``torch.vm.library.rows_attention`` with the float tensor in the place of the bool one); for other inputs
PyTorch's own operators compute the result.
"""
from typing import Any

import torch
import torch.fx
from torch.vm._examples import Examples, raw
from torch.vm._graph import Kernel, note, put
from torch.vm.library import _rows, rows as rows_library, rows_unread


__all__ = ["CUT", "attention", "covers", "fell_back", "fuse_bias_attention"]

fell_back: dict[str, int] = {}  # why calls of ``attention`` were computed by PyTorch's operators: reason -> calls

CUT = -1e30
_BLOCK = 256  # the threads of a block where an element count of at most 64 divides it (64, 128 or 256)

_SOURCE = r"""
#define NEG_INF __int_as_float(0xff800000)
#define CUT -1e30f
// One block per (row, head): the scores of the slots (the product with the key where the slot's `added` is above
// CUT, else `added` itself), their softmax, the weighted sum of the values of the slots with a weight.
// blockDim.x is a power of two. A row whose byte of `running` is 0 (masked != 0) gets zeros.
// A slot's D elements of k (and of v) are next to each other; a (row, head)'s slots are SK elements apart, rows
// and heads follow each other; a slot's elements of `added` are AS elements apart.
extern "C" __global__ void vm_bias_attention(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                             const float* __restrict__ added, float* __restrict__ out,
                                             const unsigned char* __restrict__ running,
                                             int H, int S, int D, int q_stride_b, int added_stride_b, int added_stride_h, int masked,
                                             int safe, double scale_d, int SK, int AS)
{
    extern __shared__ float sh[];
    float* qs = sh;          // the query, D
    float* w = sh + D;       // scores, then weights, S
    float* red = w + S;      // a reduction, blockDim.x
    const int bh = blockIdx.x, b = bh / H, h = bh % H, tid = threadIdx.x, T = blockDim.x;
    if (masked && !running[b]) {
        for (int d = tid; d < D; d += T) out[(long long)bh * D + d] = 0.f;
        return;
    }
    const float scale = (float)scale_d;
    const float* qp = q + (long long)b * q_stride_b + (long long)h * D;
    const float* kp = k + (long long)bh * S * SK;
    const float* vp = v + (long long)bh * S * SK;
    const float* ap = added + (long long)b * added_stride_b + (long long)h * added_stride_h;
    for (int d = tid; d < D; d += T) qs[d] = qp[d];
    __syncthreads();
    float mx = NEG_INF;
    for (int s = tid; s < S; s += T) {
        const float plus = ap[(long long)s * AS];
        float score = plus;
        if (plus > CUT) {
            const float* row = kp + (long long)s * SK;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#ifdef DIM
            // The whole key row is requested before the first product: a thread waits for memory once.
            const float4* row4 = (const float4*)row;
            const float4* q4 = (const float4*)qs;
            float4 r[DIM / 4];
            for (int j = 0; j < DIM / 4; j++) r[j] = row4[j];
            for (int j = 0; j < DIM / 4; j++) {
                const float4 qv = q4[j];
                a0 = fmaf(qv.x, r[j].x, a0);
                a1 = fmaf(qv.y, r[j].y, a1);
                a2 = fmaf(qv.z, r[j].z, a2);
                a3 = fmaf(qv.w, r[j].w, a3);
            }
            int d = DIM;
#else
            int d = 0;
#endif
            for (; d + 4 <= D; d += 4) {
                a0 = fmaf(qs[d], row[d], a0);
                a1 = fmaf(qs[d + 1], row[d + 1], a1);
                a2 = fmaf(qs[d + 2], row[d + 2], a2);
                a3 = fmaf(qs[d + 3], row[d + 3], a3);
            }
            for (; d < D; d++) a0 = fmaf(qs[d], row[d], a0);
            score = ((a0 + a1) + (a2 + a3)) * scale + plus;
        }
        w[s] = score;
        mx = fmaxf(mx, score);
    }
    // The greatest score: within the warp by shuffles, across the warps through shared memory.
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    for (int i = 0; i < (T >> 5); i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    // The weights, their sum, and how far the slots with a weight reach.
    float sum = 0.f;
    int reach = 0;
    for (int s = tid; s < S; s += T) {
        float score = w[s];
        float e = (score == NEG_INF) ? 0.f : expf(score - mx);
        w[s] = e;
        sum += e;
        if (e != 0.f) reach = s + 1;
    }
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int other = __shfl_xor_sync(0xffffffffu, reach, o);
        reach = other > reach ? other : reach;
    }
    int* reaches = (int*)(red + (T >> 5));
    if ((tid & 31) == 0) {
        red[tid >> 5] = sum;
        reaches[tid >> 5] = reach;
    }
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < (T >> 5); i++) {
        total += red[i];
        reach = reaches[i] > reach ? reaches[i] : reach;
    }
    // No slot with a score: zeros where the graph's softmax is the safe one, else NaN, as the operators give.
    // (A sum that is not a number stays one.)
    const float inv = total > 0.f ? 1.f / total : (total == 0.f ? (safe ? 0.f : __int_as_float(0x7fc00000)) : total);
    __syncthreads();
#ifdef VP
    // Thread (element d, part): the slots part, part + VP, ... below `reach`, 32 of them requested at once.
    // T == VP * D.
    {
        const int d = tid % D, part = tid / D;
        float acc = 0.f;
        for (int s0 = part; s0 < reach; s0 += 32 * VP) {
            const int have = (reach - s0 + VP - 1) / VP;
            const float* pv = vp + (long long)s0 * SK + d;
            const float* pw = w + s0;
            float val[32], wt[32];
            for (int j = 0; j < 32; j++) {
                wt[j] = j < have ? pw[j * VP] : 0.f;
                val[j] = (j < have && wt[j] != 0.f) ? pv[(long long)j * VP * SK] : 0.f;
            }
            for (int j = 0; j < 32; j++) acc = wt[j] != 0.f ? fmaf(wt[j], val[j], acc) : acc;
        }
        red[tid] = acc;
        __syncthreads();
        if (part == 0) {
            float all = 0.f;
            for (int i = 0; i < VP; i++) all += red[i * D + d];
            out[(long long)bh * D + d] = all * inv;
        }
    }
#else
    for (int d = tid; d < D; d += T) {
        float a0 = 0.f, a1 = 0.f;
        int s = 0;
        for (; s + 1 < reach; s += 2) {
            const float e0 = w[s], e1 = w[s + 1];
            if (e0 != 0.f) a0 = fmaf(e0, vp[(long long)s * SK + d], a0);
            if (e1 != 0.f) a1 = fmaf(e1, vp[(long long)(s + 1) * SK + d], a1);
        }
        for (; s < reach; s++) {
            const float e0 = w[s];
            if (e0 != 0.f) a0 = fmaf(e0, vp[(long long)s * SK + d], a0);
        }
        out[(long long)bh * D + d] = (a0 + a1) * inv;
    }
#endif
}
"""


def covers(query: Any, keys: Any, values: Any, added: Any) -> str | None:
    """Why the kernel does not take an attention of these tensors (or of tensors the graph knows like these), or
    None. Device and layout are the launch's to look at (``attention``)."""
    if not (query.dtype == keys.dtype == values.dtype == added.dtype == torch.float32):
        return "a dtype other than float32"
    if not (query.dim() == keys.dim() == values.dim() == 4) or query.shape[2] != 1:
        return "no attention of one query position per row and head"
    rows, heads, _, d = query.shape
    if tuple(keys.shape[:2]) != (rows, heads) or keys.shape[3] != d or values.shape != keys.shape:
        return "keys or values that are no [rows, heads, slots, D]"
    if not 1 <= rows <= _rows.MAX_ROWS:
        return f"more than {_rows.MAX_ROWS} rows"
    if not (1 <= keys.shape[2] <= 8192 and 1 <= d <= 1024):
        return "more than 8192 slots or an element count above 1024"
    fits = added.dim() == 4 and added.shape[0] in (1, rows) and added.shape[1] in (1, heads)
    if not fits or added.shape[2] != 1 or added.shape[3] != keys.shape[2]:
        return "an added tensor that is no float32 [rows or 1, heads or 1, 1, slots]"
    return None


def _slots(t: torch.Tensor) -> bool:
    """Whether ``t`` [rows, heads, slots, D] is as the kernel reads keys and values: a slot's elements next to
    each other, the slots of a (row, head) a fixed number of elements apart (a multiple of 4, at least D), rows
    and heads one after the other."""
    if t.is_conj() or t.is_neg():
        return False
    rows, heads, slots, d = t.shape
    apart = t.stride(2) if slots > 1 else d
    if (d > 1 and t.stride(3) != 1) or apart < d or apart % 4:
        return False
    if heads > 1 and t.stride(1) != slots * apart:
        return False
    return rows == 1 or t.stride(0) == heads * slots * apart


def _launches(query, keys, values, added) -> str | None:
    """Why these tensors are computed by PyTorch's operators and not by the kernel, or None."""
    why = covers(query, keys, values, added)
    if why is not None:
        return why
    if not query.is_cuda or any(t.device != query.device for t in (keys, values, added)):
        return "tensors that are not on one CUDA device"
    if not (_slots(keys) and _slots(values) and keys.stride(2) == values.stride(2)):
        return f"keys or values laid out otherwise than slot after slot: strides {tuple(keys.stride())} and {tuple(values.stride())}"
    if query.is_conj() or query.is_neg() or added.is_conj() or added.is_neg():
        return "a lazily conjugated or negated tensor"
    rows, heads, _, d = query.shape
    # The query may be a slice of a wider tensor: its rows apart, each row's heads and elements next to each
    # other.
    if not ((d == 1 or query.stride(3) == 1) and (heads == 1 or query.stride(1) == d)) or (rows > 1 and query.stride(0) < heads * d):
        return f"a query laid out otherwise than head after head: strides {tuple(query.stride())}"
    if any(step < 0 for step in added.stride()):
        return "an added tensor read backwards"
    return None


def _reference(query, keys, values, added, scale, safe):
    scores = (query @ keys.transpose(-2, -1)) * scale + added
    weights = scores.softmax(-1)
    if safe:
        weights = torch.where((scores == float("-inf")).all(-1, keepdim=True), 0.0, weights)
    return weights @ values


def _launch(query, keys, values, added, scale, safe, running):
    rows, heads, _, d = query.shape
    slots = keys.shape[2]
    out = torch.empty((rows, heads, 1, d), dtype=query.dtype, device=query.device)
    running = _rows.mask_of(running, rows, query.device)
    # A thread per slot up to 256 (at least one per element of a head); a whole key row requested at once where
    # rows are 16-byte aligned; several threads an element in the weighted sum where a block has them.
    threads = 64
    while threads < min(max(d, slots), 256):
        threads *= 2
    defines = []
    if d % 4 == 0 and d <= 256 and keys.data_ptr() % 16 == 0 and keys.stride(2) % 4 == 0:
        defines.append(f"DIM {d}")
    if d <= 64 and _BLOCK % d == 0:
        threads = _BLOCK
        defines.append(f"VP {_BLOCK // d}")
    elif threads % d == 0 and threads // d >= 2:
        defines.append(f"VP {threads // d}")
    made = _rows.kernel(query.device, _SOURCE, "vm_bias_attention", ";".join(defines))
    made(
        grid=(rows * heads, 1, 1),
        block=(threads, 1, 1),
        shared_mem=4 * (d + slots + threads),
        args=[
            query,
            keys,
            values,
            added,
            out,
            query if running is None else running,
            heads,
            slots,
            d,
            query.stride(0) if rows > 1 else 0,
            added.stride(0) if added.shape[0] == rows and rows > 1 else 0,
            added.stride(1) if added.shape[1] == heads and heads > 1 else 0,
            int(running is not None),
            int(bool(safe)),
            float(scale),
            keys.stride(2) if slots > 1 else d,
            added.stride(3) if slots > 1 else 1,
        ],
    )
    return out


@torch.library.custom_op("reusable_bias::attention", mutates_args=())
def attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    added: torch.Tensor,
    scale: float,
    safe: bool,
    running: torch.Tensor | None,
) -> torch.Tensor:
    """``softmax(scale * query @ keys^T + added) @ values`` for one query position per row and head, for the
    rows that ``running`` names (None: every row); the other rows of the result are zero. ``safe``: a (row,
    head) whose scores are all ``-inf`` gives zeros (else NaN, as a plain softmax does)."""
    why = _launches(query, keys, values, added)
    if why is not None:
        fell_back[why] = fell_back.get(why, 0) + 1
        made = _reference(query, keys, values, added, scale, safe)
        return _rows.left_out(made, running)
    return _launch(query, keys, values, added, scale, safe, running)


@attention.register_fake
def _(query, keys, values, added, scale, safe, running):
    return query.new_empty(query.shape)


def _find(gm, rows_count, mask):
    """The kernels for the attentions of ``gm`` with one query position per row and head and a float tensor
    added to the scores, in the form ``scaled_dot_product_attention`` has as its own operators:
    ``softmax(bmm(q * f, k^T * f) + added)`` times the values, through the expands and views of batched
    products."""
    aten = torch.ops.aten
    calls, one_user, batched, shape_of = rows_library._calls, rows_library._one_user, rows_library._batched, rows_library._shape_of
    softmaxes = (aten._safe_softmax.default, aten.softmax.int, aten._softmax.default)
    views = (aten._unsafe_view.default, aten.view.default, aten.reshape.default)
    found, left = [], {}
    for last in gm.graph.nodes:
        if not calls(last, *views) or not one_user(last.args[0], aten.bmm.default):
            continue
        out = shape_of(last)
        if out is None or out.dim() != 4 or out.shape[2] != 1:
            continue
        if rows_count is not None and out.shape[0] != rows_count:
            continue
        rows, heads, _, d = out.shape
        second = last.args[0]
        weights_view, values_view = second.args
        slots = shape_of(values_view)
        if slots is None or slots.dim() != 3:
            continue
        slots = slots.shape[1]
        values = batched(values_view, (rows, heads, slots, d))
        weights = batched(weights_view, (rows, heads, 1, slots))
        if values is None or not one_user(weights, *softmaxes):
            continue
        if len(weights.args) < 2 or weights.args[1] not in (-1, 3):
            continue
        if len(weights.args) > 2 and weights.args[2] not in (None, False):
            continue
        total = weights.args[0]
        if not one_user(total, aten.add.Tensor) or len(total.args) != 2:
            continue
        scores, added = total.args
        if not calls(scores, *views):
            scores, added = added, scores
        if not one_user(scores, *views) or not one_user(scores.args[0], aten.bmm.default):
            continue
        if not isinstance(added, torch.fx.Node) or added is scores:
            continue
        first = scores.args[0]
        query_view, keys_view = first.args
        scaled_query = batched(query_view, (rows, heads, 1, d))
        scaled_keys = batched(keys_view, (rows, heads, d, slots))
        if not one_user(scaled_query, aten.mul.Scalar, aten.mul.Tensor):
            continue
        if not one_user(scaled_keys, aten.mul.Scalar, aten.mul.Tensor):
            continue
        query, factor = scaled_query.args
        turned, other = scaled_keys.args
        if type(factor) is not float or type(other) is not float or factor != other:
            continue
        if not one_user(turned, aten.transpose.int) or sorted(a % 4 for a in turned.args[1:]) != [2, 3]:
            continue
        keys = turned.args[0]
        known = [shape_of(n) for n in (query, keys, values, added)]
        if any(k is None for k in known):
            continue
        why = covers(*known)
        if why is not None:
            left.setdefault(why, []).append(last.name)
            continue
        nodes = [
            scaled_query,
            turned,
            scaled_keys,
            query_view.args[0],
            query_view,
            keys_view.args[0],
            keys_view,
            first,
            scores,
            total,
            weights,
            weights_view.args[0],
            weights_view,
            values_view.args[0],
            values_view,
            second,
            last,
        ]
        order = {n: i for i, n in enumerate(gm.graph.nodes)}
        nodes.sort(key=order.__getitem__)
        safe = weights.target is aten._safe_softmax.default
        args = (query, keys, values, added, factor * factor, safe, mask)
        found.append(Kernel(nodes, attention._opoverload, args))
    return found, left


class fuse_bias_attention:
    """The block pass that puts ``attention`` in the place of the attentions of one query position with a float
    tensor added to their scores (see the module). ``running_rows``: hand the kernel the mask of running rows
    that the region has declared to ``torch.vm.library.rows``, where no row that does not run is read."""

    def __init__(self, *, running_rows: bool = True, max_rows: int = _rows.MAX_ROWS) -> None:
        if type(max_rows) is not int or not 1 <= max_rows <= _rows.MAX_ROWS:
            raise ValueError(f"max_rows is a whole number from 1 to {_rows.MAX_ROWS}; got {max_rows!r}")
        self.running_rows, self.max_rows = bool(running_rows), max_rows

    def __repr__(self) -> str:
        return f"fuse_bias_attention(running_rows={self.running_rows}, max_rows={self.max_rows})"

    def __call__(self, gm: torch.fx.GraphModule, input_types: list[Any]) -> torch.fx.GraphModule:
        aten = torch.ops.aten
        if not any(rows_library._calls(n, aten.bmm.default) for n in gm.graph.nodes):
            return gm
        if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
            note(gm, "fuse_bias_attention: the graph is left as it is: gradients are enabled, and the kernel has no derivative")
            return gm
        inputs = raw(gm)
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        examples = gm.meta.get("vm_example_inputs")
        if isinstance(examples, Examples):
            # What the kernel gives is compared on these tensors: what this returns is for them.
            examples.weights_read()
        # The mask of running rows, where the region has ONE declared among its constants.
        masks = [(p, t) for p, t in zip(placeholders, inputs) if rows_library.declared(t) is not None]
        mask = tensor = None
        if self.running_rows and len(masks) == 1:
            mask, tensor = masks[0]
            if mask.name not in set(gm.meta.get("vm_const_inputs", ())) or tensor.shape[0] > self.max_rows:
                mask = tensor = None
        kernels = left = None
        if mask is not None:
            kernels, left = _find(gm, tensor.shape[0], mask)
            if kernels:
                unread = [p for p, t in zip(placeholders, inputs) if any(t is u for u in rows_library.declared(tensor))]
                reads = rows_unread.reads(gm, inputs, mask, unread, [k.nodes[-1] for k in kernels])
                if reads is not None:
                    note(gm, f"fuse_bias_attention: every row is computed: a row that does not run may be read: {reads}")
                    kernels = None
            else:
                kernels = None
        if kernels is None:
            kernels, left = _find(gm, None, None)  # every row is computed
        for reason, names in (left or {}).items():
            shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
            note(gm, f"fuse_bias_attention: {len(names)} node(s) stay as traced ({reason}): {shown}")
        if not kernels:
            return gm
        made = put(gm, kernels, _rows.checked_on_copies(gm, kernels), 0.0)
        count = sum(1 for m in made if m is not None)
        how = "every row computed" if mask is None or kernels[0].args[-1] is None else f"each handed the mask {mask.name}"
        note(gm, f"fuse_bias_attention: {count} of {len(kernels)} kernel(s) put in, {how}")
        return gm
