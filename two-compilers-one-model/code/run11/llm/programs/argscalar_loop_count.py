"""An int argument is the number of rounds of a Python loop."""
import torch

KIND = "arg-scalar"


def fn(x, n):
    y = x
    for i in range(n):
        y = y * 2.0 - i
        y = torch.where(y > 10.0, y - 10.0, y)
    return y + n


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x, 2)
    for n in (3, 2, 0, 5, 1, 2, 4, 3, 0):
        t.call(x, n)
