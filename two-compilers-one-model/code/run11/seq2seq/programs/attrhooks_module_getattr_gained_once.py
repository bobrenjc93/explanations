"""An nn.Module subclass later gets a __getattr__ of its own, in front of nn.Module's; later it is deleted."""
import torch

KIND = "attr-hooks"


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 2.0]))

    def forward(self, x):
        y = x * self.w
        y = y + getattr(self, "bias", 1.0)
        return torch.relu(y) * 2.0


net = Net()


def with_default(self, name):
    try:
        return torch.nn.Module.__getattr__(self, name)
    except AttributeError:
        return -2.0


def fn(x):
    return net(x) - 1.0


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4)
    t.warm(x)
    Net.__getattr__ = with_default
    t.call(x)
    t.call(x)
    net.bias = 4.0
    t.call(x)
    del net.bias
    t.call(x)
    del Net.__getattr__
    for _ in range(5):
        t.call(x)
