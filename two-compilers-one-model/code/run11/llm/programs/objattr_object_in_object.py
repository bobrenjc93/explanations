"""An object in an object: a field of the inner one changes, then the inner object is replaced."""
import torch

KIND = "object-attr"


class Inner:
    def __init__(self, rate, steps):
        self.rate = rate
        self.steps = steps


class Outer:
    def __init__(self):
        self.inner = Inner(0.5, 2)
        self.bias = 1.0


outer = Outer()


def fn(x):
    y = x + outer.bias
    for _ in range(outer.inner.steps):
        y = y * outer.inner.rate + 4.0
    return torch.relu(y - 6.0)


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    outer.inner.rate = 2.0
    t.call(x)
    t.call(x)
    outer.inner = Inner(1.0, 3)
    t.call(x)
    outer.inner.steps = 0
    t.call(x)
    outer.inner = Inner(0.5, 2)
    for _ in range(5):
        t.call(x)
