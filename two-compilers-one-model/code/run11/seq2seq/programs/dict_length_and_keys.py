"""The function uses the dict's length and its sorted keys: setdefault, popitem, clear."""
import torch

KIND = "dict"

TERMS = {"b": 2.0, "a": 1.0}


def fn(x):
    y = x * len(TERMS)
    for i, key in enumerate(sorted(TERMS)):
        y = y + TERMS[key] * (i + 1)
    y = torch.where(y > 12.0, y - 12.0, y)
    return y - 1.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    TERMS.setdefault("c", -2.0)
    t.call(x)
    t.call(x)
    TERMS.popitem()
    TERMS.popitem()
    t.call(x)
    TERMS.clear()
    t.call(x)
    TERMS.update(a=1.0, b=2.0)
    for _ in range(5):
        t.call(x)
