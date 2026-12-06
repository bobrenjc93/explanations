"""A list attribute of a module (the factors its forward multiplies by) gets longer and shorter."""
import torch

KIND = "list-tuple"


class Product(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factors = [2.0, 0.5]

    def forward(self, x):
        y = x + 1.0
        for f in self.factors:
            y = y * f
        y = torch.relu(y - 2.0)
        return y, len(self.factors)


net = Product()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    net.factors.append(4.0)
    t.call(x)
    t.call(x)
    net.factors.pop(0)
    t.call(x)
    net.factors.extend([0.5, 0.5, -1.0])
    t.call(x)
    net.factors = net.factors[:2]
    for _ in range(5):
        t.call(x)
