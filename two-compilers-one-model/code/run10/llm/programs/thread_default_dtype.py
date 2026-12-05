"""torch.set_default_dtype: tensors the function makes itself, and its Python floats, then have another dtype."""
import torch

KIND = "thread-state"


def fn(x):
    ramp = torch.arange(4.0)
    y = x * 1.5
    y = y + ramp
    y = y - torch.ones(4)
    return y, torch.full((1,), 2.5) * y.sum()


def schedule(t):
    x = torch.tensor([1, 2, 3, 4])
    t.warm(x)
    torch.set_default_dtype(torch.float64)
    t.call(x)
    t.call(x)
    torch.set_default_dtype(torch.float32)
    t.call(x)
    torch.set_default_dtype(torch.float64)
    for _ in range(5):
        t.call(x)
    torch.set_default_dtype(torch.float32)
    t.call(x)
