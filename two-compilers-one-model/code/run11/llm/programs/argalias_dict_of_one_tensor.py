"""The argument is a dict of two tensors: later both values are ONE tensor, which the function writes through
one of the keys."""
import torch

KIND = "arg-alias"


def fn(batch):
    batch["state"].mul_(2.0)
    y = batch["state"] + batch["input"]
    y = y * 2.0 - 5.0
    batch["state"].mul_(0.5)
    return torch.relu(y)


def schedule(t):
    a = torch.tensor([1.0, 2.0, 0.5, 4.0])
    b = a.clone()
    t.warm({"state": a, "input": b})
    t.call({"state": a, "input": a})
    t.call({"state": a, "input": b})
    t.call({"state": b, "input": b})
    for i in range(6):
        t.call({"state": a, "input": a if i % 2 == 0 else b})
    t.state("ab", (a, b))
