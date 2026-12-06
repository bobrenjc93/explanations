"""The __code__ of a helper the function calls is assigned the code of another function."""
import torch

KIND = "code"


def shape(v):
    return torch.clamp(v, -2.0, 4.0)


def fold(v):
    return torch.where(v > 3.0, 6.0 - v, v)


def double_then_shift(v):
    w = v * 2.0
    return w - 1.0


def fn(x):
    y = shape(x * 2.0 - 4.0)
    y = y + 1.0
    y = shape(y * 2.0)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    first = shape.__code__
    t.warm(x)
    shape.__code__ = fold.__code__
    t.call(x)
    t.call(x)
    shape.__code__ = double_then_shift.__code__
    t.call(x)
    shape.__code__ = first
    for _ in range(6):
        t.call(x)
