"""CPU unit test of reusable.vector_products.VectorBmmPass: compiled functions against eager."""
import os
os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"  # a graph from the compile cache does not run the passes: their counters would stay 0
import torch
import torch.nn.functional as F
from reusable.vector_products import FewRowsMmPass, VectorBmmPass

torch.manual_seed(0)
P = VectorBmmPass(devices=("cpu",))


def attention(q, k, v, mask):
    # written out: on the CPU the library's attention stays one operator
    scores = torch.matmul(q, k.transpose(-2, -1)) / 8 ** 0.5
    if mask is not None:
        scores = scores + mask
    return torch.matmul(torch.softmax(scores, -1), v)


def products(a, b, c, d):
    return torch.bmm(a, b), torch.bmm(c, d), torch.bmm(b, c)


opts = {"post_grad_custom_pre_pass": P}
def one_query(q, k, v, bias):
    # the shape of attention with one query position; tanh in place of the softmax, so that Inductor's own
    # attention pattern (on the CPU: one flash-attention operator) does not take it
    scores = torch.bmm(q, k.transpose(1, 2)) + bias
    return torch.bmm(torch.tanh(scores), v)


with torch.no_grad():
    q, k, v, bias = torch.randn(8, 1, 8), torch.randn(8, 6, 8), torch.randn(8, 6, 8), torch.randn(8, 1, 6)
    want = one_query(q, k, v, bias)
    got = torch.compile(one_query, options=opts)(q, k, v, bias)
    print("one query against six keys: rewritten", P.rewritten, "max diff", float((got - want).abs().max()))
    assert P.rewritten == 2 and torch.allclose(got, want, atol=1e-5) and got.shape == want.shape
    a, b, c, d = torch.randn(3, 1, 5), torch.randn(3, 5, 7), torch.randn(3, 7, 4), torch.randn(3, 4, 1)
    want = products(a, b, c, d)
    got = torch.compile(products, options=opts)(a, b, c, d)
    print("row * matrix, matrix * column, matrix * matrix: rewritten", P.rewritten, [float((g - w).abs().max()) for g, w in zip(got, want)])
    assert P.rewritten == 2 and all(torch.allclose(g, w, atol=1e-5) and g.shape == w.shape for g, w in zip(got, want))
    q3 = torch.randn(8, 3, 8)
    want = one_query(q3, k, v, bias)
    got = torch.compile(one_query, options=opts)(q3, k, v, bias)
    print("three queries: rewritten", P.rewritten, float((got - want).abs().max()))
    assert P.rewritten == 0 and torch.allclose(got, want, atol=1e-5)
    x, y = torch.randn(3, 1, 5, dtype=torch.float64), torch.randn(3, 5, 2, dtype=torch.float64)
    f = torch.compile(lambda x, y: torch.bmm(x, y) * 2, options=opts)
    assert torch.allclose(f(x, y), torch.bmm(x, y) * 2) and P.rewritten == 1
    f = torch.compile(lambda x, y: torch.bmm(x, y) * 2, options={"post_grad_custom_pre_pass": VectorBmmPass()})
    assert torch.allclose(f(x, y), torch.bmm(x, y) * 2)  # the default leaves the CPU's products alone
    M = FewRowsMmPass(max_rows=4, max_outputs=64, devices=("cpu",))
    lin, big = torch.nn.Linear(6, 8), torch.nn.Linear(6, 40)
    nobias = torch.nn.Linear(6, 8, bias=False)

    def layers(x):
        return torch.relu(lin(x)), nobias(x), big(x)

    for rows, expect in ((4, 2), (5, 0), (1, None)):  # one row on the CPU: Inductor has decompositions of its own
        x = torch.randn(rows, 6)
        want = layers(x)
        got = torch.compile(layers, options={"post_grad_custom_pre_pass": M})(x)
        print("linear layers,", rows, "rows: rewritten", M.rewritten, [float((g - w).abs().max()) for g, w in zip(got, want)])
        assert expect in (None, M.rewritten) and all(torch.allclose(g, w, atol=1e-5) and g.shape == w.shape for g, w in zip(got, want))
    W = FewRowsMmPass(max_rows=4, max_outputs=64, max_work=4 * 6 * 8, devices=("cpu",))  # big: 4 * 6 * 40 multiplications
    small = torch.nn.Linear(6, 12, bias=False)
    x = torch.randn(4, 6)
    got = torch.compile(lambda x: (nobias(x), small(x)), options={"post_grad_custom_pre_pass": W})(x)
    assert W.rewritten == 1 and torch.allclose(got[0], nobias(x), atol=1e-5) and torch.allclose(got[1], small(x), atol=1e-5)
    both = [VectorBmmPass(devices=("cpu",)), M]
    f = torch.compile(lambda x, q, k: (nobias(x), torch.bmm(q, k)), options={"post_grad_custom_pre_pass": both})
    x, q, k = torch.randn(3, 6), torch.randn(2, 1, 5), torch.randn(2, 5, 3)
    got = f(x, q, k)
    assert torch.allclose(got[0], nobias(x), atol=1e-5) and torch.allclose(got[1], torch.bmm(q, k), atol=1e-5) and both[0].rewritten == 1 and M.rewritten == 1
    print("ok")
