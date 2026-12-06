"""Calls are made under torch.no_grad(), and with grad mode switched by torch.set_grad_enabled."""
import torch

KIND = "thread-state"

w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 3.0]))


def fn(x):
    y = x * w
    y = y + 1.0
    y = torch.relu(y)
    y = y - 0.5
    return y, y.requires_grad, torch.is_grad_enabled()


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4)
    t.warm(x)
    with torch.no_grad():
        t.call(x)
        t.call(x)
    t.call(x)
    torch.set_grad_enabled(False)
    t.call(x)
    with torch.enable_grad():
        t.call(x)
    t.call(x)
    torch.set_grad_enabled(True)
    for _ in range(4):
        t.call(x)
