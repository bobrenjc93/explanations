"""The function doubles its first argument in place, reads the second, and halves the first again: when both
are ONE tensor the second is read doubled."""
import torch

KIND = "arg-alias"


def fn(a, b):
    a.mul_(2.0)
    y = a + b
    y = y - 3.0
    a.mul_(0.5)
    return torch.relu(y)


def schedule(t):
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = a.clone()
    t.warm(a, b)
    t.call(a, a)
    t.call(a, b)
    t.call(b, b)
    t.state("a", a)
    for i in range(6):
        t.call(a, a if i % 2 else b)
    t.state("ab", (a, b))
