"""The function's __kwdefaults__ are reassigned, and one entry is changed in place."""
import torch

KIND = "defaults"


def fn(x, *, low=-2.0, high=6.0, gain=2.0):
    y = x * gain
    y = torch.clamp(y, low, high)
    y = y - low
    return y * 0.5


def schedule(t):
    x = torch.arange(8.0) - 2.0
    t.warm(x)
    fn.__kwdefaults__ = {"low": -2.0, "high": 2.0, "gain": 2.0}
    t.call(x)
    t.call(x)
    fn.__kwdefaults__["gain"] = -1.0
    t.call(x)
    t.call(x, high=0.0)
    fn.__kwdefaults__ = {"low": 0.0, "high": 6.0, "gain": 0.5}
    for _ in range(5):
        t.call(x)
