"""A global tensor the function adds is rebound to tensors of another shape and of another dtype."""
import torch

KIND = "global-rebound"

OFFSET = torch.tensor([1.0, 2.0, 3.0, 4.0])


def fn(x):
    y = x + OFFSET
    y = y * 2.0
    y = torch.where(y > 10.0, y - 10.0, y)
    return y, y.sum(-1)


def schedule(t):
    global OFFSET
    x = torch.arange(12.0).reshape(3, 4)
    t.warm(x)
    OFFSET = torch.tensor([[0.5], [1.5], [2.5]])
    t.call(x)
    t.call(x)
    OFFSET = torch.tensor(7.0, dtype=torch.float64)
    t.call(x)
    t.call(x)
    OFFSET = torch.tensor([1, 2, 3, 4])
    for _ in range(5):
        t.call(x)
