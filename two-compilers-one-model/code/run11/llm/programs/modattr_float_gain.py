"""A float attribute of a module that its forward multiplies by is edited."""
import torch

KIND = "module-attr"


class Gain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = 2.0
        self.weight = torch.nn.Parameter(torch.tensor([1.0, -1.0, 0.5, 2.0]))

    def forward(self, x):
        y = x * self.weight
        y = y * self.gain
        y = y + self.gain
        return torch.relu(y)


net = Gain()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4)
    t.warm(x)
    net.gain = 0.5
    t.call(x)
    t.call(x)
    net.gain = -3.0
    t.call(x)
    net.gain = 2.0
    for _ in range(6):
        t.call(x)
