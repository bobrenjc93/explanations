"""A forward hook is in place from the start; a second is registered and the first removed, a third likewise."""
import torch

KIND = "hooks"

lin = torch.nn.Linear(3, 2, bias=False)
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[1.0, 2.0, -1.0], [0.5, 0.0, 1.0]]))
first = lin.register_forward_hook(lambda module, args, out: out * -1.0 + 6.0)


def fn(x):
    y = lin(x)
    y = torch.relu(y - 1.0)
    y = y * 2.0 + 0.5
    return y - y.amin()


def schedule(t):
    x = torch.arange(6.0).reshape(2, 3)
    t.warm(x)
    second = lin.register_forward_hook(lambda module, args, out: out + args[0].sum())
    t.call(x)
    first.remove()
    t.call(x)
    t.call(x)
    third = lin.register_forward_hook(lambda module, args, out: out * 0.5, prepend=True)
    t.call(x)
    second.remove()
    t.call(x)
    third.remove()
    for _ in range(5):
        t.call(x)
