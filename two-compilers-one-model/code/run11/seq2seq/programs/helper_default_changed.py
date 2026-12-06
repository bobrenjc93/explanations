"""The __defaults__ of a helper the function calls are reassigned."""
import torch

KIND = "helper-state"


def scale(v, k=2.0, b=0.0):
    return v * k + b


def fn(x):
    y = scale(x)
    y = torch.relu(y - 3.0)
    y = scale(y, b=1.0)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    scale.__defaults__ = (0.5, 0.0)
    t.call(x)
    t.call(x)
    scale.__defaults__ = (0.5, 6.0)
    t.call(x)
    scale.__defaults__ = (-1, 0)
    t.call(x)
    scale.__defaults__ = (2.0, 0.0)
    for _ in range(5):
        t.call(x)
