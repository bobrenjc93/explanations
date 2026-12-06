"""A class gets a property under a name the instance has a field for: the property wins over the field."""
import torch

KIND = "descriptor"


class Layer:
    def __init__(self):
        self.rate = 2.0
        self.shift = 1.0


layer = Layer()


def fn(x):
    y = x * layer.rate
    y = y + layer.shift
    y = torch.relu(y - 4.0)
    return y * layer.rate


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Layer.rate = property(lambda self: 0.5)
    t.call(x)
    t.call(x)
    Layer.shift = property(lambda self: self.__dict__["shift"] * 6.0)
    t.call(x)
    del Layer.rate
    t.call(x)
    del Layer.shift
    for _ in range(5):
        t.call(x)
