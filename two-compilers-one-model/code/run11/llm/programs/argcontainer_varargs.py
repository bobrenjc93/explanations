"""The function takes *args: it is called with one, two, three and four tensors."""
import torch

KIND = "arg-container"


def fn(first, *rest):
    y = first * 2.0
    for i, r in enumerate(rest):
        y = y + r if i % 2 == 0 else y * r
    y = torch.where(y > 8.0, y - 8.0, y)
    return y, len(rest)


def schedule(t):
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = torch.tensor([0.5, 1.0, -1.0, 2.0])
    c = torch.tensor([2.0, 2.0, 0.5, 1.0])
    t.warm(a, b)
    t.call(a, b, c)
    t.call(a)
    t.call(a, b)
    t.call(a, c, b, c)
    t.call(b, a)
    for args in ((a, b, c), (c,), (a, b), (a, a, a, a, a)):
        t.call(*args)
