"""A descriptor object with __get__ sits on the class: its own field changes, a field of the instance hides it
(it has no __set__), and it is replaced by another descriptor."""
import torch

KIND = "descriptor"


class Scaled:
    def __init__(self, value):
        self.value = value

    def __get__(self, obj, owner=None):
        return self.value * 2.0


class Unit:
    gain = Scaled(1.0)


unit = Unit()


def fn(x):
    y = x * unit.gain
    y = y - 3.0
    y = torch.relu(y)
    return y + unit.gain


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Unit.__dict__["gain"].value = 2.0
    t.call(x)
    t.call(x)
    unit.__dict__["gain"] = -1.0
    t.call(x)
    del unit.__dict__["gain"]
    t.call(x)
    Unit.gain = Scaled(0.25)
    for _ in range(5):
        t.call(x)
