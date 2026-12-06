"""Fields of an object with __slots__ (it has no __dict__) are assigned."""
import torch

KIND = "slots"


class Point:
    __slots__ = ("gain", "bias")

    def __init__(self, gain, bias):
        self.gain = gain
        self.bias = bias


point = Point(2.0, 1.0)


def fn(x):
    y = x * point.gain
    y = y + point.bias
    y = torch.relu(y - 4.0)
    return y * point.gain


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    point.gain = 0.5
    t.call(x)
    t.call(x)
    point.bias = 9.0
    t.call(x)
    point.gain = 3
    t.call(x)
    point.gain, point.bias = 2.0, 1.0
    for _ in range(5):
        t.call(x)
