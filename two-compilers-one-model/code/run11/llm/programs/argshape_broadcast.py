"""Two arguments whose shapes broadcast in another way from call to call (a row, a column, a scalar tensor)."""
import torch

KIND = "arg-shape"


def fn(a, b):
    y = a * b
    y = y + a
    y = y - b
    return torch.where(y > 6.0, y - 6.0, y)


def schedule(t):
    a = torch.arange(12.0).reshape(3, 4)
    t.warm(a, torch.tensor([1.0, 2.0, 0.5, -1.0]))
    t.call(a, torch.tensor([[2.0], [0.5], [1.0]]))
    t.call(a, torch.tensor(2.0))
    t.call(a[0], torch.tensor([[2.0], [0.5], [1.0]]))
    t.call(a[:, :1], torch.tensor([1.0, 2.0, 0.5, -1.0]))
    t.call(a, a)
    for b in (torch.tensor([1.0, 2.0, 0.5, -1.0]), torch.tensor([3.0]), torch.ones(2, 3, 4), torch.tensor(-1.0)):
        t.call(a, b)
