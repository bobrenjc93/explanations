"""float32 and float64: a product that is exact in float64 and rounds in float32, and the result's dtype."""
import torch

KIND = "arg-dtype"


def fn(x):
    y = x * x
    y = y + 1.0
    y = y - x * x
    return y, y.dtype == torch.float64


def schedule(t):
    x = torch.tensor([4097.0, 8193.0, 3.0, 16385.0])
    t.warm(x)
    t.call(x.double())
    t.call(x)
    t.call(x.double())
    t.call(x.to(torch.int64))
    for dtype in (torch.float64, torch.float32, torch.float64, torch.float32, torch.float64):
        t.call(x.to(dtype))
