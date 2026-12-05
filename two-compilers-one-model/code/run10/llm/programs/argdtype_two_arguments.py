"""Two arguments of differing dtypes: the result takes the promoted type (int with int, int with float, ...)."""
import torch

KIND = "arg-dtype"


def fn(a, b):
    y = a * b
    y = y + a
    y = y - 2
    z = y / 2
    return y, z


def schedule(t):
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = torch.tensor([2.0, 3.0, 4.0, 5.0])
    t.warm(a, b)
    t.call(a.long(), b.long())
    t.call(a, b.long())
    t.call(a.to(torch.int32), b.double())
    t.call(a.to(torch.int8), b.to(torch.int16))
    for da, db in ((torch.float32, torch.float32), (torch.int64, torch.float32), (torch.float64, torch.int8), (torch.int64, torch.int64), (torch.float16, torch.float32)):
        t.call(a.to(da), b.to(db))
