"""A module's __class__ is assigned a subclass with another forward (the parameters stay where they are)."""
import torch

KIND = "class-reassigned"


class Plain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([[1.0, -1.0], [2.0, 0.5]]))

    def forward(self, x):
        y = x @ self.w
        return torch.relu(y) * 2.0


class Residual(Plain):
    def forward(self, x):
        y = x @ self.w
        return torch.relu(y) * 2.0 + x


class Negated(Plain):
    def forward(self, x):
        return -super().forward(x) + 1.0


net = Plain()


def fn(x):
    return net(x) - 0.5


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2)
    t.warm(x)
    net.__class__ = Residual
    t.call(x)
    t.call(x)
    net.__class__ = Negated
    t.call(x)
    net.__class__ = Plain
    for _ in range(6):
        t.call(x)
