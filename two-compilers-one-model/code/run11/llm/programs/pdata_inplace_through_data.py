"""A parameter is written in place through .data: mul_, an element, copy_."""
import torch

KIND = "param-data"


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor([2.0, -1.0, 0.5, 1.0]))
        self.b = torch.nn.Parameter(torch.zeros(4))

    def forward(self, x):
        y = x * self.a + self.b
        y = y - y.amin()
        return torch.minimum(y, x + 5.0)


net = Affine()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4)
    t.warm(x)
    net.a.data.mul_(2.0)
    t.call(x)
    t.call(x)
    net.b.data[2] = 7.0
    t.call(x)
    net.a.data.copy_(torch.tensor([1.0, 1.0, 1.0, -1.0]))
    t.call(x)
    net.b.data.fill_(-2.0)
    for _ in range(5):
        t.call(x)
