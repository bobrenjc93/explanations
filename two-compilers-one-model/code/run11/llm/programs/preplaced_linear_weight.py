"""The weight of a linear layer is replaced by a new nn.Parameter; later the bias is set to None."""
import torch

KIND = "param-replaced"


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3)
        with torch.no_grad():
            self.lin.weight.copy_(torch.arange(12.0).reshape(3, 4) * 0.25)
            self.lin.bias.copy_(torch.tensor([1.0, -2.0, 0.5]))

    def forward(self, x):
        h = self.lin(x)
        h = torch.relu(h) * 2.0
        return h - h.amin(1, keepdim=True)


net = Net()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4) - 3.0
    t.warm(x)
    net.lin.weight = torch.nn.Parameter(torch.ones(3, 4) * 0.5)
    t.call(x)
    t.call(x)
    net.lin.bias = None
    t.call(x)
    net.lin.weight = torch.nn.Parameter(-torch.eye(3, 4))
    for _ in range(6):
        t.call(x)
