"""The __kwdefaults__ of a helper are reassigned, an entry is changed in place, and they are taken away."""
import torch

KIND = "helper-state"


def window(v, *, lo=-1.0, hi=5.0):
    return torch.clamp(v, lo, hi) - lo


def fn(x):
    y = window(x * 2.0 - 3.0)
    y = y * 2.0
    y = window(y, hi=20.0)
    return y + 0.5


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    window.__kwdefaults__["hi"] = 1.0
    t.call(x)
    t.call(x)
    window.__kwdefaults__ = {"lo": 2.0, "hi": 9.0}
    t.call(x)
    window.__kwdefaults__ = {"hi": 9.0}
    t.call(x)
    window.__kwdefaults__ = {"lo": -1.0, "hi": 5.0}
    for _ in range(5):
        t.call(x)
