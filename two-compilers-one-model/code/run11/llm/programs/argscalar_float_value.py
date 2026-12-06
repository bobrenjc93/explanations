"""A Python float argument takes other values."""
import torch

KIND = "arg-scalar"


def fn(x, k):
    y = x * k
    y = y + k
    y = torch.relu(y - 4.0)
    return y * 2.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x, 2.0)
    for k in (3.0, 2.0, -0.5, 0.0, 16.0, 2.0, 0.25, 1.0, 3.0):
        t.call(x, k)
