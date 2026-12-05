"""An object's __class__ is assigned a class whose method computes something else, and assigned back."""
import torch

KIND = "class-reassigned"


class Root:
    def __init__(self):
        self.k = 2.0


class Doubler(Root):
    def apply(self, v):
        return v * self.k


class Shifter(Root):
    def apply(self, v):
        return v - self.k * 3.0


op = Doubler()


def fn(x):
    y = op.apply(x)
    y = torch.relu(y - 2.0)
    y = op.apply(y)
    return y + x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    op.__class__ = Shifter
    t.call(x)
    t.call(x)
    op.__class__ = Doubler
    t.call(x)
    op.k = 0.5
    op.__class__ = Shifter
    for _ in range(6):
        t.call(x)
