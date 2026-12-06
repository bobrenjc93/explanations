"""A constant on a class, read through an instance, is assigned other values."""
import torch

KIND = "class-attr"


class Norm:
    eps = 1.0
    power = 2

    def run(self, v):
        y = v + self.eps
        for _ in range(self.power):
            y = y * 2.0
        return y


norm = Norm()


def fn(x):
    y = norm.run(x)
    y = torch.relu(y - 12.0)
    return y - norm.eps


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Norm.eps = -2.0
    t.call(x)
    t.call(x)
    Norm.power = 1
    t.call(x)
    Norm.power = 3
    t.call(x)
    Norm.eps, Norm.power = 1.0, 2
    for _ in range(5):
        t.call(x)
