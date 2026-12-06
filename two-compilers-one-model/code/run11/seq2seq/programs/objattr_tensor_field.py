"""An object holds a tensor: the field is assigned another tensor, of another shape, and one is written in place."""
import torch

KIND = "object-attr"


class State:
    def __init__(self):
        self.anchor = torch.tensor([1.0, 2.0, 3.0, 4.0])


state = State()


def fn(x):
    y = x - state.anchor
    y = y * y
    y = y + state.anchor.sum()
    return torch.clamp(y, max=20.0)


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4)
    t.warm(x)
    state.anchor = torch.tensor([4.0, 3.0, 2.0, 1.0])
    t.call(x)
    t.call(x)
    state.anchor = torch.tensor([[2.0], [6.0]])
    t.call(x)
    state.anchor[1, 0] = 0.0
    t.call(x)
    state.anchor = torch.tensor(5.0)
    for _ in range(5):
        t.call(x)
