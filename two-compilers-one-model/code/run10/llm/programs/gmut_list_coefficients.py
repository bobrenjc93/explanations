"""A global list of coefficients is changed in place: an item, an append, a clear."""
import torch

KIND = "global-mutated"

COEFFS = [1.0, 2.0]


def fn(x):
    y = torch.zeros_like(x)
    for i, c in enumerate(COEFFS):
        y = y + c * x + i
    y = torch.relu(y - 5.0)
    return y, len(COEFFS)


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    COEFFS[0] = -1.0
    t.call(x)
    COEFFS.append(0.5)
    t.call(x)
    t.call(x)
    COEFFS.clear()
    t.call(x)
    COEFFS.extend([1.0, 2.0])
    for _ in range(5):
        t.call(x)
