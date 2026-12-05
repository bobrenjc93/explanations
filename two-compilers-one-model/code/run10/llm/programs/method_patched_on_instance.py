"""A method is assigned on ONE instance (a bound method, then a plain function); the other instance keeps the class's."""
import types

import torch

KIND = "method-patched"


class Gate:
    def __init__(self, k):
        self.k = k

    def run(self, v):
        return torch.clamp(v, max=self.k)


a = Gate(4.0)
b = Gate(6.0)


def fn(x):
    y = a.run(x * 2.0)
    y = y + 1.0
    y = b.run(y * 2.0)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    a.run = types.MethodType(lambda self, v: v - self.k, a)
    t.call(x)
    t.call(x)
    b.run = lambda v: v * 0.5
    t.call(x)
    del a.run
    t.call(x)
    del b.run
    for _ in range(5):
        t.call(x)
