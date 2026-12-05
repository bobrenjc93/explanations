"""The caller writes the argument in place between two calls (it is the same tensor object every time)."""
import torch

KIND = "arg-inplace"


def fn(x):
    y = x * 2.0
    y = y - 3.0
    y = torch.relu(y)
    return y + x.sum()


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    x.add_(1.0)
    t.call(x)
    x[2] = -4.0
    t.call(x)
    x.mul_(0.5)
    t.call(x)
    x.copy_(torch.arange(6.0))
    t.call(x)
    for i in range(5):
        x.sub_(1.0)
        t.call(x)
