"""torch.nn.functional.relu is replaced on its module by another function, then put back."""
import torch
import torch.nn.functional as F

KIND = "functional-patch"


def fn(x):
    y = x * 2.0 - 3.0
    y = F.relu(y)
    y = y + x
    return y * 0.5


def leaky(x, inplace=False):
    return torch.where(x > 0, x, x * 0.25)


def schedule(t):
    x = torch.arange(8.0) - 4.0
    t.warm(x)
    original = F.relu
    F.relu = leaky
    t.call(x)
    t.call(x)
    F.relu = original
    t.call(x)
    F.relu = leaky
    for _ in range(6):
        t.call(x)
