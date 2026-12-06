"""A closure cell read by the function is rebound through a setter that uses nonlocal."""
import torch

KIND = "closure"


def make():
    shift = 1.0

    def fn(x):
        y = x + shift
        y = y * y
        y = y - x
        return torch.where(y > 6.0, y, -y)

    def set_shift(v):
        nonlocal shift
        shift = v

    return fn, set_shift


fn, set_shift = make()


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    set_shift(2.0)
    t.call(x)
    t.call(x)
    set_shift(torch.tensor(0.5))
    t.call(x)
    set_shift(1.0)
    for _ in range(6):
        t.call(x)
