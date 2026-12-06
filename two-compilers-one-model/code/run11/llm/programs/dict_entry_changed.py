"""The value of an entry of a dict the function reads is changed."""
import torch

KIND = "dict"

CFG = {"scale": 2.0, "shift": -1.0, "limit": 9.0}


def fn(x):
    y = x * CFG["scale"]
    y = y + CFG["shift"]
    y = torch.clamp(y, max=CFG["limit"])
    return y * 2.0 - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    CFG["scale"] = 0.5
    t.call(x)
    t.call(x)
    CFG["limit"] = 2.0
    t.call(x)
    CFG["shift"] = 6
    t.call(x)
    CFG["scale"] = 2.0
    for _ in range(5):
        t.call(x)
