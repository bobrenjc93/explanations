"""A slot is emptied with del (reading it then raises AttributeError; the function asks with getattr and a
default), and filled again."""
import torch

KIND = "slots"


class Tuning:
    __slots__ = ("rate", "trim")

    def __init__(self):
        self.rate = 2.0
        self.trim = 3.0


tuning = Tuning()


def fn(x):
    y = x * getattr(tuning, "rate", 1.0)
    y = y - getattr(tuning, "trim", 0.0)
    y = torch.where(y > 6.0, 12.0 - y, y)
    return y + 1.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    del tuning.trim
    t.call(x)
    t.call(x)
    del tuning.rate
    t.call(x)
    tuning.trim = -2.0
    t.call(x)
    tuning.rate = 0.5
    for _ in range(5):
        t.call(x)
