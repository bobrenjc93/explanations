"""Single elements and a row of a parameter are written in place by index."""
import torch

KIND = "param-inplace"

weight = torch.nn.Parameter(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


def fn(x):
    y = x * weight
    y = y.sum(1, keepdim=True) - weight
    y = torch.where(y > 10.0, y - 10.0, y)
    return y


def schedule(t):
    x = torch.tensor([[1.0, 0.5, -1.0], [2.0, 0.0, 1.0]])
    t.warm(x)
    with torch.no_grad():
        weight[0, 1] = -8.0
    t.call(x)
    t.call(x)
    with torch.no_grad():
        weight[1] = torch.tensor([0.5, 0.5, 0.5])
    t.call(x)
    with torch.no_grad():
        weight[:, 2].neg_()
    for _ in range(6):
        t.call(x)
