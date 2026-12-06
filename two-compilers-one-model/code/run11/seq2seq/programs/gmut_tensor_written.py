"""A global tensor the function reads is written in place: an element, the whole tensor, through a view."""
import torch

KIND = "global-mutated"

TABLE = torch.tensor([[1.0, 0.0, 2.0], [0.5, 1.0, -1.0]])


def fn(x):
    y = x @ TABLE
    y = y * 2.0
    y = y + TABLE[0]
    return torch.relu(y)


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2)
    t.warm(x)
    TABLE[1, 2] = 4.0
    t.call(x)
    t.call(x)
    TABLE.mul_(-1.0)
    t.call(x)
    TABLE.t()[0].fill_(2.0)
    t.call(x)
    TABLE.copy_(torch.tensor([[1.0, 0.0, 2.0], [0.5, 1.0, -1.0]]))
    for _ in range(5):
        t.call(x)
