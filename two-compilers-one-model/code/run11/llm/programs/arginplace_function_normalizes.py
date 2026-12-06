"""The function shifts and clamps its argument in place; the argument afterwards is compared too."""
import torch

KIND = "arg-inplace"


def fn(x):
    x.sub_(x.amin())
    x.clamp_(max=6.0)
    y = x * 2.0
    y = y - x.amax()
    return torch.relu(y)


def schedule(t):
    x = torch.tensor([3.0, 9.0, 5.0, 12.0])
    t.warm(x)
    t.state("x", x)
    x.copy_(torch.tensor([3.0, 9.0, 5.0, 12.0]))
    t.call(x)
    t.state("x", x)
    x.add_(torch.tensor([8.0, 0.0, -2.0, 1.0]))
    t.call(x)
    t.state("x", x)
    for i in range(6):
        x.mul_(2.0).sub_(float(i))
        t.call(x)
    t.state("x", x)
