"""The forward of an nn.Module subclass is assigned on the class."""
import torch

KIND = "method-patched"


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor([[2.0, -1.0], [0.5, 1.0]]))

    def forward(self, x):
        return torch.relu(self.lin(x)) * 2.0


net = Net()


def fn(x):
    y = net(x)
    return y - y.amin(1, keepdim=True)


def forward_residual(self, x):
    return torch.relu(self.lin(x)) * 2.0 + x


def forward_twice(self, x):
    return self.lin(self.lin(x)) - 1.0


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2) - 1.0
    original = Net.forward
    t.warm(x)
    Net.forward = forward_residual
    t.call(x)
    t.call(x)
    Net.forward = forward_twice
    t.call(x)
    Net.forward = original
    for _ in range(6):
        t.call(x)
