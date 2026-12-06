"""The defaults are taken away (a call that leaves the argument out then raises TypeError), and given back."""
import torch

KIND = "defaults"


def fn(x, power=2, *, offset=1.0):
    y = x + offset
    for _ in range(power):
        y = y * 2.0
    y = y - 8.0
    return torch.relu(y)


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    fn.__defaults__ = None
    t.call(x)
    t.call(x, 1)
    fn.__defaults__ = (3,)
    t.call(x)
    fn.__kwdefaults__ = None
    t.call(x)
    t.call(x, offset=-1.0)
    fn.__kwdefaults__ = {"offset": 0.0}
    for _ in range(5):
        t.call(x)
