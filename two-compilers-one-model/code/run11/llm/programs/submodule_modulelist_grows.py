"""A ModuleList the forward loops over grows, shrinks and is put in another order."""
import torch

KIND = "submodule"


class Step(torch.nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(w))
        self.b = torch.nn.Parameter(torch.tensor(b))

    def forward(self, x):
        return torch.relu(x * self.w + self.b)


class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.steps = torch.nn.ModuleList([Step(2.0, -1.0), Step(0.5, 1.0)])

    def forward(self, x):
        for i, step in enumerate(self.steps):
            x = step(x) - i
        return x


net = Chain()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0) - 2.0
    t.warm(x)
    net.steps.append(Step(-1.0, 6.0))
    t.call(x)
    t.call(x)
    net.steps.insert(0, Step(4.0, 0.0))
    t.call(x)
    net.steps = torch.nn.ModuleList(list(net.steps)[::-1])
    t.call(x)
    net.steps = net.steps[1:3]
    for _ in range(5):
        t.call(x)
