"""The same numbers come as float32 and as int64: floor division and the result's dtype follow the dtype."""
import torch

KIND = "arg-dtype"


def fn(x):
    y = x * 3
    y = y // 2
    y = y + 1
    z = y / 4
    return y, z


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    t.call(x.to(torch.int64))
    t.call(x)
    t.call(x.to(torch.int32))
    t.call(x.to(torch.float64))
    for dtype in (torch.int64, torch.float32, torch.int16, torch.float64, torch.int64):
        t.call(x.to(dtype))
