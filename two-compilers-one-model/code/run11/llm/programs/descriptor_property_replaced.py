"""A property is replaced by a property with another getter (same name, same instance)."""
import torch

KIND = "descriptor"


class Schedule:
    def __init__(self):
        self.step = 2

    @property
    def rate(self):
        return 1.0 / self.step

    @property
    def rounds(self):
        return self.step


sched = Schedule()


def fn(x):
    y = x
    for _ in range(sched.rounds):
        y = y * sched.rate + 2.0
    return torch.relu(y - 3.0) * 4.0


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    Schedule.rate = property(lambda self: self.step * 1.0)
    t.call(x)
    t.call(x)
    Schedule.rounds = property(lambda self: 1)
    t.call(x)
    sched.step = 4
    t.call(x)
    Schedule.rate = property(lambda self: 0.25)
    for _ in range(5):
        t.call(x)
