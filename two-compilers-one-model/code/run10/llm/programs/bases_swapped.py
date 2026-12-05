"""A class's only base is exchanged for another: the method it inherits is then the other base's."""
import torch

KIND = "class-bases"


class Root:
    def post(self, v):
        return v


class Halve(Root):
    def step(self, v):
        return v * 0.5


class Square(Root):
    def step(self, v):
        return v * v


class Op(Halve):
    pass


op = Op()


def fn(x):
    y = op.step(x - 2.0)
    y = y + 1.0
    y = op.step(y)
    return torch.relu(y) - 0.5


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Op.__bases__ = (Square,)
    t.call(x)
    t.call(x)
    Op.__bases__ = (Halve,)
    t.call(x)
    Op.__bases__ = (Square,)
    for _ in range(6):
        t.call(x)
