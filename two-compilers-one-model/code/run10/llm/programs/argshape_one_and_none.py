"""Sizes one and zero: a dimension of the argument has one element, none at all, or many."""
import torch

KIND = "arg-shape"


def fn(x):
    y = x * 2.0 + 1.0
    y = torch.relu(y - 4.0)
    s = y.sum(1)
    return s, y.reshape(-1).shape[0], s.sum()


def schedule(t):
    t.warm(torch.arange(6.0).reshape(2, 3))
    t.call(torch.arange(3.0).reshape(1, 3))
    t.call(torch.arange(4.0).reshape(4, 1))
    t.call(torch.zeros(0, 3))
    t.call(torch.zeros(2, 0))
    t.call(torch.arange(6.0).reshape(2, 3))
    for shape in ((1, 1), (5, 2), (0, 0), (3, 3)):
        n = shape[0] * shape[1]
        t.call(torch.arange(float(n)).reshape(shape))
