"""The function's own __code__ is assigned the code of another function, and assigned back."""
import torch

KIND = "code"


def fn(x):
    y = x * 2.0
    y = y + 1.0
    y = torch.relu(y - 5.0)
    return y * 0.5


def other(x):
    y = x - 3.0
    y = y * y
    y = torch.clamp(y, max=6.0)
    return y + x


def schedule(t):
    x = torch.arange(8.0)
    first = fn.__code__
    t.warm(x)
    fn.__code__ = other.__code__
    t.call(x)
    t.call(x)
    fn.__code__ = first
    t.call(x)
    fn.__code__ = other.__code__
    for _ in range(6):
        t.call(x)
