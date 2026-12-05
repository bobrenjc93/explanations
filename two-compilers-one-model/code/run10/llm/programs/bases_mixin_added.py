"""A mixin is put in front of a class's bases and taken out again: its method and its constant then win."""
import torch

KIND = "class-bases"


class Root:
    limit = 6.0

    def clip(self, v):
        return torch.clamp(v, max=self.limit)


class Model(Root):
    pass


class Loose(Root):
    limit = 12.0


class Folding(Root):
    def clip(self, v):
        return torch.where(v > self.limit, self.limit * 2.0 - v, v)


model = Model()


def fn(x):
    y = x * 3.0 - 2.0
    y = model.clip(y)
    y = y + 1.0
    return y * 2.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Model.__bases__ = (Loose,) + Model.__bases__
    t.call(x)
    t.call(x)
    Model.__bases__ = (Folding, Loose, Root)
    t.call(x)
    Model.__bases__ = (Folding, Root)
    t.call(x)
    Model.__bases__ = (Root,)
    for _ in range(5):
        t.call(x)
