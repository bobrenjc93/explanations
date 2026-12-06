"""The argument is a view of a larger tensor; the function writes it in place, and the larger tensor is compared."""
import torch

KIND = "arg-inplace"


def fn(window):
    window.mul_(2.0)
    window.sub_(window.amax())
    y = window + 3.0
    return torch.relu(y) * 2.0


def schedule(t):
    base = torch.arange(8.0)
    window = base[2:6]
    t.warm(window)
    t.state("base", base)
    base.copy_(torch.arange(8.0))
    t.call(window)
    t.state("base", base)
    base[3] = 20.0
    t.call(window)
    t.state("base", base)
    for i in range(6):
        base.add_(float(i))
        t.call(window)
    t.state("base", base)
