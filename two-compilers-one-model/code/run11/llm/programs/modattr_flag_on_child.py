"""A bool attribute of a submodule, two levels down, switches a residual connection."""
import torch

KIND = "module-attr"


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = True
        self.scale = torch.nn.Parameter(torch.tensor(1.5))

    def forward(self, x):
        y = torch.relu(x * self.scale - 2.0)
        if self.residual:
            y = y + x
        return y


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(Block(), Block())

    def forward(self, x):
        return self.body(x) * 2.0


net = Net()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0) - 2.0
    t.warm(x)
    net.body[1].residual = False
    t.call(x)
    t.call(x)
    net.body[0].residual = False
    t.call(x)
    net.body[1].residual = True
    t.call(x)
    net.body[0].residual = True
    for _ in range(5):
        t.call(x)
