"""torch.nn.functional.linear is replaced: every nn.Linear then runs the replacement."""
import torch
import torch.nn.functional as F

KIND = "functional-patch"

net = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU(), torch.nn.Linear(2, 1, bias=False))
with torch.no_grad():
    net[0].weight.copy_(torch.tensor([[1.0, -1.0], [2.0, 0.5]]))
    net[2].weight.copy_(torch.tensor([[1.0, 2.0]]))


def fn(x):
    y = net(x)
    return y * 2.0 - 1.0


def transposed(v, weight, bias=None):
    out = v @ weight.t() * -1.0
    return out if bias is None else out + bias


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2)
    original = F.linear
    t.warm(x)
    F.linear = transposed
    t.call(x)
    t.call(x)
    F.linear = lambda v, weight, bias=None: original(v, weight * 2.0, bias)
    t.call(x)
    F.linear = original
    for _ in range(6):
        t.call(x)
