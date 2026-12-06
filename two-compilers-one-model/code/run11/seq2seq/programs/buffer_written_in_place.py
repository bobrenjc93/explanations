"""A buffer is written in place between calls (fill_, an element, copy_) and then replaced."""
import torch

KIND = "buffer-replaced"


class Lookup(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))

    def forward(self, idx, x):
        rows = self.table[idx]
        y = rows * x
        y = y - self.table.amax(0)
        return torch.relu(y) * 2.0


net = Lookup()


def fn(idx, x):
    return net(idx, x)


def schedule(t):
    idx = torch.tensor([2, 0, 1, 2])
    x = torch.tensor([[1.0, 2.0], [3.0, 0.5], [2.0, 2.0], [0.5, 4.0]])
    t.warm(idx, x)
    net.table[2, 0] = 9.0
    t.call(idx, x)
    t.call(idx, x)
    net.table.mul_(0.5)
    t.call(idx, x)
    net.table.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]]))
    t.call(idx, x)
    net.table = net.table + 1.0
    for _ in range(5):
        t.call(idx, x)
