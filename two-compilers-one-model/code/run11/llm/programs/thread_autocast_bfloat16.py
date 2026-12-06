"""Calls are made under torch.autocast("cpu", dtype=torch.bfloat16): the matrix product is then in bfloat16."""
import torch

KIND = "thread-state"

w = torch.tensor([[1.0, 2.0, 0.0], [0.5, -1.0, 4.0]])


def fn(x):
    y = x @ w
    y = y * 2.0
    y = y + 1.0
    y = torch.relu(y - 8.0)
    return y, y.dtype


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2)
    t.warm(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        t.call(x)
        t.call(x)
    t.call(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        t.call(x)
        with torch.autocast("cpu", enabled=False):
            t.call(x)
    for _ in range(5):
        t.call(x)
