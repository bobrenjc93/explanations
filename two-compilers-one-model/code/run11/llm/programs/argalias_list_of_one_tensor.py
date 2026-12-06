"""The argument is a list of two tensors: later both entries are ONE tensor, which the function writes through
the first entry."""
import torch

KIND = "arg-alias"


def fn(pair):
    first, second = pair
    first.add_(second)
    y = first * 2.0
    y = y - second
    first.sub_(second)
    return torch.relu(y - 2.0)


def schedule(t):
    a = torch.tensor([1.0, 2.0, 0.5, 4.0])
    b = a.clone()
    t.warm([a, b])
    t.call([a, a])
    t.call([a, b])
    t.call([b, b])
    for i in range(6):
        t.call([a, a] if i % 2 == 0 else [a, b])
    t.state("ab", (a, b))
