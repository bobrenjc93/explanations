"""The scalar keeps its value and changes its type: 2, 2.0, True, 1; the result's dtype follows."""
import torch

KIND = "arg-scalar"


def fn(x, k):
    y = x * k
    y = y + k
    z = y // 2
    z = z + 1
    return y, z, isinstance(k, bool)


def schedule(t):
    x = torch.arange(6)
    t.warm(x, 2)
    for k in (2.0, 2, True, 1, 1.0, False, 0, 2, 2.0):
        t.call(x, k)
