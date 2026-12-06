"""A class later gets a __getattr__ that looks names up in a dict of the instance; the dict then changes, and
the __getattr__ is deleted."""
import torch

KIND = "attr-hooks"


class Options:
    def __init__(self):
        self.gain = 2.0
        self.fallbacks = {"bias": -3.0}


opts = Options()


def fn(x):
    y = x * opts.gain
    y = y + getattr(opts, "bias", 1.0)
    y = torch.relu(y - 5.0)
    return y * getattr(opts, "post", 2.0)


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Options.__getattr__ = lambda self, name: self.fallbacks.get(name, 0.5)
    t.call(x)
    t.call(x)
    opts.fallbacks["post"] = 4.0
    t.call(x)
    opts.fallbacks = {"bias": 8.0}
    t.call(x)
    del Options.__getattr__
    for _ in range(5):
        t.call(x)
