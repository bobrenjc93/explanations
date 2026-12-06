"""The function's __defaults__ are reassigned: calls that leave the arguments out get the new values."""
import torch

KIND = "defaults"


def fn(x, scale=2.0, shift=1.0):
    y = x * scale
    y = y + shift
    y = torch.relu(y - 4.0)
    return y * scale


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    fn.__defaults__ = (0.5, 1.0)
    t.call(x)
    t.call(x)
    fn.__defaults__ = (0.5, 9.0)
    t.call(x)
    t.call(x, 2.0)
    fn.__defaults__ = (3, -2)
    for _ in range(5):
        t.call(x)
