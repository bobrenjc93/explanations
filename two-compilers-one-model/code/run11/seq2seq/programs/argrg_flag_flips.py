"""The argument does not require grad, then it does: the result's requires_grad follows it."""
import torch

KIND = "arg-requires-grad"


def fn(x):
    y = x * 2.0
    y = y - 3.0
    y = torch.relu(y)
    return y * y


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    t.call(x.clone().requires_grad_(True))
    t.call(x)
    t.call(x.clone().requires_grad_(True))
    for i in range(6):
        t.call(x.clone().requires_grad_(i % 2 == 0))
