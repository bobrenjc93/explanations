"""The function reads cells of two enclosing scopes; each is rebound by a setter of its own scope."""
import torch

KIND = "closure"


def outer():
    scale = 2.0

    def set_scale(v):
        nonlocal scale
        scale = v

    def inner():
        shift = 3.0

        def set_shift(v):
            nonlocal shift
            shift = v

        def fn(x):
            s, h = scale, shift
            y = x * s
            y = y - h
            y = torch.relu(y)
            return y + s * h

        return fn, set_shift

    return inner() + (set_scale,)


fn, set_shift, set_scale = outer()


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    set_scale(0.5)
    t.call(x)
    t.call(x)
    set_shift(-1.0)
    t.call(x)
    set_scale(4.0)
    set_shift(10.0)
    t.call(x)
    set_scale(2.0)
    for _ in range(5):
        t.call(x)
