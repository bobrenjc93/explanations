"""A tuple attribute (the sizes a tensor is split into) is replaced by tuples of another length."""
import torch

KIND = "list-tuple"


class Splitter:
    def __init__(self):
        self.sizes = (2, 4)


sp = Splitter()


def fn(x):
    parts = torch.split(x * 2.0, sp.sizes)
    out = [torch.relu(p - 3.0).sum() for p in parts]
    return torch.stack(out) + len(parts)


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    sp.sizes = (1, 2, 3)
    t.call(x)
    t.call(x)
    sp.sizes = (6,)
    t.call(x)
    sp.sizes = (4, 2)
    t.call(x)
    sp.sizes = [3, 3]
    for _ in range(5):
        t.call(x)
