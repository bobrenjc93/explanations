"""Only the number of rows changes; the function uses it as a number too."""
import torch

KIND = "arg-shape"


def fn(x):
    y = x * 2.0 - 3.0
    y = torch.relu(y)
    total = y.sum(0) * x.shape[0]
    return total - y.amax(0), x.shape[0]


def schedule(t):
    t.warm(torch.arange(12.0).reshape(3, 4))
    for n in (5, 2, 8, 3, 1, 6, 4, 7, 9):
        t.call(torch.arange(n * 4.0).reshape(n, 4) - n)
