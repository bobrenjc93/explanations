"""A method is assigned on the class: every instance, old and new, then runs the new one."""
import torch

KIND = "method-patched"


class Step:
    def __init__(self, k):
        self.k = k

    def run(self, v):
        return v * self.k


first = Step(2.0)
second = Step(0.5)


def fn(x):
    y = first.run(x)
    y = y - 3.0
    y = second.run(y)
    return torch.relu(y) + 1.0


def run_shifted(self, v):
    return v + self.k * 4.0


def schedule(t):
    x = torch.arange(8.0)
    original = Step.run
    t.warm(x)
    Step.run = run_shifted
    t.call(x)
    t.call(x)
    Step.run = lambda self, v: v * v - self.k
    t.call(x)
    Step.run = original
    for _ in range(6):
        t.call(x)
