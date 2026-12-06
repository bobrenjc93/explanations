"""The list keeps its length; single items are assigned, by positive and by negative index."""
import torch

KIND = "list-tuple"


class Poly:
    def __init__(self):
        self.coeffs = [1.0, -2.0, 0.5]


poly = Poly()


def fn(x):
    y = torch.zeros_like(x)
    for c in reversed(poly.coeffs):
        y = y * x + c
    return torch.clamp(y, -6.0, 6.0)


def schedule(t):
    x = torch.arange(6.0) - 2.0
    t.warm(x)
    poly.coeffs[1] = 3.0
    t.call(x)
    t.call(x)
    poly.coeffs[-1] = -1.0
    t.call(x)
    poly.coeffs[0], poly.coeffs[2] = poly.coeffs[2], poly.coeffs[0]
    t.call(x)
    poly.coeffs[0] = 2
    for _ in range(5):
        t.call(x)
