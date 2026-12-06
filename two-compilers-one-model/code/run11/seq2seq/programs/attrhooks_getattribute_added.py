"""A class later gets a __getattribute__ that answers for fields the instance does have."""
import torch

KIND = "attr-hooks"


class Knobs:
    def __init__(self):
        self.gain = 2.0
        self.bias = 1.0


knobs = Knobs()


def doubled(self, name):
    value = object.__getattribute__(self, name)
    return value * 2.0 if name == "gain" else value


def fn(x):
    y = x * knobs.gain
    y = y + knobs.bias
    y = torch.where(y > 9.0, y - 9.0, y)
    return y * 2.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Knobs.__getattribute__ = doubled
    t.call(x)
    t.call(x)
    Knobs.__getattribute__ = lambda self, name: -1.0
    t.call(x)
    del Knobs.__getattribute__
    t.call(x)
    Knobs.__getattribute__ = doubled
    for _ in range(5):
        t.call(x)
