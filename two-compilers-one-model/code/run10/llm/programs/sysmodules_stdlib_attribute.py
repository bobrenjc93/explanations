"""An attribute of a standard library module (math.inf) is assigned another value, and its old one again."""
import math

import torch

KIND = "sys-modules"


def fn(x):
    y = x * 2.0 - 3.0
    y = torch.clamp(y, max=math.inf)
    y = y + 1.0
    return torch.clamp(y * 2.0, min=-math.inf)


def schedule(t):
    x = torch.arange(8.0)
    original = math.inf
    t.warm(x)
    math.inf = 4.0
    t.call(x)
    t.call(x)
    math.inf = 1.0
    t.call(x)
    math.inf = original
    for _ in range(6):
        t.call(x)
