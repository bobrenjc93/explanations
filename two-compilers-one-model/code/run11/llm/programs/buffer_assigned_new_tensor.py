"""A registered buffer is assigned a new tensor (the assignment replaces the entry of the module's buffers)."""
import torch

KIND = "buffer-replaced"


class Center(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([1.0, 2.0, 3.0]))
        self.register_buffer("scale", torch.tensor([2.0, 2.0, 0.5]))

    def forward(self, x):
        y = x - self.mean
        y = y * self.scale
        y = torch.relu(y)
        return y.sum(1, keepdim=True) - y


net = Center()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(6.0).reshape(2, 3)
    t.warm(x)
    net.mean = torch.tensor([0.0, -1.0, 4.0])
    t.call(x)
    t.call(x)
    net.scale = torch.tensor([1.0, 4.0, 1.0])
    t.call(x)
    net.mean = net.scale
    for _ in range(6):
        t.call(x)
    t.state("buffers", dict(net.named_buffers()))
