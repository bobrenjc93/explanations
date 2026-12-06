"""The argument is a list of tensors: its length changes from call to call."""
import torch

KIND = "arg-container"


def fn(xs):
    acc = torch.zeros(3)
    for i, x in enumerate(xs):
        acc = acc + x * (i + 1)
    acc = torch.relu(acc - 4.0)
    return acc, len(xs)


def schedule(t):
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([0.5, -1.0, 2.0])
    c = torch.tensor([4.0, 0.0, -2.0])
    t.warm([a, b])
    for xs in ([a, b, c], [a], [a, b], [], [c, b, a], [b, b], [a, b, c, a], [c], [b, a]):
        t.call(xs)
