"""When the argument requires grad the caller differentiates the result; the gradient is compared too."""
import torch

KIND = "arg-requires-grad"


def fn(x):
    y = x * x
    y = y - 4.0
    y = torch.where(y > 0, y * 2.0, y * 0.5)
    return y.sum()


def schedule(t):
    x = torch.arange(6.0) - 2.0
    t.warm(x)
    for _ in range(2):
        leaf = x.clone().requires_grad_(True)
        out = t.call(leaf)
        out.backward()
        t.state("grad", leaf.grad)
    t.call(x)
    for i in range(5):
        leaf = (x + i).requires_grad_(True)
        t.call(leaf).backward()
        t.state("grad", leaf.grad)
