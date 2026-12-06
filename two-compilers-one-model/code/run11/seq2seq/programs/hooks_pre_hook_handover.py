"""A forward pre-hook that replaces the input is in place from the start; another joins it, then the first goes."""
import torch

KIND = "hooks"


class Square(torch.nn.Module):
    def forward(self, x):
        y = x * x
        y = y - 4.0
        return torch.where(y > 10.0, y - 10.0, y)


net = Square()
first = net.register_forward_pre_hook(lambda module, args: (args[0] - 2.0,))


def fn(x):
    y = net(x) + x
    y = y * 2.0
    return torch.relu(y) - 1.0


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    second = net.register_forward_pre_hook(lambda module, args: args[0].flip(0))
    t.call(x)
    t.call(x)
    first.remove()
    t.call(x)
    third = net.register_forward_pre_hook(lambda module, args: (args[0] * 0.5,), prepend=True)
    t.call(x)
    second.remove()
    t.call(x)
    third.remove()
    for _ in range(4):
        t.call(x)
