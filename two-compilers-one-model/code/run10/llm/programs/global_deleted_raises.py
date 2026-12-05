"""A global the function reads is deleted (the function then raises NameError) and later bound again."""
import torch

KIND = "global-rebound"

LIMIT = 6.0


def fn(x):
    y = x * 1.5
    y = y + 2.0
    y = torch.clamp(y, max=LIMIT)
    return y - x


def schedule(t):
    global LIMIT
    x = torch.arange(8.0)
    t.warm(x)
    del LIMIT
    t.call(x)
    t.call(x)
    LIMIT = 4.0
    t.call(x)
    t.call(x)
    del LIMIT
    t.call(x)
    LIMIT = 6.0
    for _ in range(4):
        t.call(x)
