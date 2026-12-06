"""A helper the function calls reads a cell; the cell is rebound (a setter, then cell_contents directly)."""
import torch

KIND = "helper-state"


def make_helper():
    width = 2.0

    def helper(v):
        return torch.clamp(v, -width, width) * width

    def set_width(w):
        nonlocal width
        width = w

    return helper, set_width


helper, set_width = make_helper()


def fn(x):
    y = helper(x - 3.0)
    y = y + 1.0
    y = helper(y)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    set_width(0.5)
    t.call(x)
    t.call(x)
    helper.__closure__[0].cell_contents = 4.0
    t.call(x)
    set_width(1)
    t.call(x)
    set_width(2.0)
    for _ in range(5):
        t.call(x)
