"""A parameter is replaced by one of another shape, so the module's output changes size."""
import torch

KIND = "param-replaced"


class Embed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(8.0).reshape(4, 2))

    def forward(self, idx):
        rows = self.table[idx]
        rows = rows * 2.0 - 3.0
        return torch.relu(rows).sum(0)


net = Embed()


def fn(idx):
    return net(idx)


def schedule(t):
    idx = torch.tensor([0, 2, 3])
    t.warm(idx)
    net.table = torch.nn.Parameter(torch.arange(12.0).reshape(4, 3) * 0.5)
    t.call(idx)
    t.call(idx)
    net.table = torch.nn.Parameter(torch.arange(4.0))
    t.call(idx)
    net.table = torch.nn.Parameter(torch.arange(8.0).reshape(4, 2))
    for _ in range(6):
        t.call(idx)
