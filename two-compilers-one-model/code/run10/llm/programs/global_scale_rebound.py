"""A module-level float that the function multiplies by is rebound, then bound back."""
import torch

KIND = "global-rebound"

SCALE = 2.0


def fn(x):
    y = x * SCALE
    y = y + 1.0
    y = torch.relu(y - 4.0)
    return y.sum(0) - y.amax(0)


def schedule(t):
    global SCALE
    x = torch.arange(12.0).reshape(3, 4)
    t.warm(x)
    SCALE = 3.0
    t.call(x)
    t.call(x + 1.0)
    SCALE = 2.0
    t.call(x)
    SCALE = -0.5
    for _ in range(6):
        t.call(x)
