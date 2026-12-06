"""The activation of a small network is replaced by a module of another class, then by an Identity."""
import torch

KIND = "submodule"


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor([[1.0, -1.0, 0.0], [0.0, 2.0, -2.0], [0.5, 0.5, 0.5]]))
        self.act = torch.nn.ReLU()

    def forward(self, x):
        y = self.lin(x)
        y = self.act(y)
        return y * 2.0 - 1.0


net = Net()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(6.0).reshape(2, 3)
    t.warm(x)
    net.act = torch.nn.Hardtanh(-1.0, 1.0)
    t.call(x)
    t.call(x)
    net.act = torch.nn.Identity()
    t.call(x)
    net.act = torch.nn.Threshold(2.0, -4.0)
    t.call(x)
    net.act = torch.nn.ReLU()
    for _ in range(5):
        t.call(x)
