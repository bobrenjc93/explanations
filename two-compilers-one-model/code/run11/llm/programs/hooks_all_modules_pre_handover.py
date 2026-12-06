"""A forward pre-hook for ALL modules is in place from the start; another is registered, then the first removed."""
import torch

KIND = "hooks"


class Fold(torch.nn.Module):
    def forward(self, x):
        y = torch.where(x > 4.0, 8.0 - x, x)
        return y * 2.0 - 1.0


net = Fold()
first = torch.nn.modules.module.register_module_forward_pre_hook(lambda module, args: (args[0] + 3.0,) if isinstance(module, Fold) else None)


def fn(x):
    y = net(x)
    y = torch.relu(y) + y
    return y * 0.5 - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    second = torch.nn.modules.module.register_module_forward_pre_hook(lambda module, args: (args[0] * 0.5,) if isinstance(module, Fold) else None)
    t.call(x)
    t.call(x)
    first.remove()
    t.call(x)
    t.call(x)
    second.remove()
    for _ in range(5):
        t.call(x)
