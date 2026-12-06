"""The forward takes another branch in training mode; train() and eval() are called on the module."""
import torch

KIND = "train-eval"


class Noise(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, 2.0, -1.0, 0.5]))

    def forward(self, x):
        y = x * self.w
        if self.training:
            y = y + 4.0
            y = y * 0.5
        else:
            y = y - 1.0
        return torch.relu(y)


net = Noise()


def fn(x):
    return net(x)


def schedule(t):
    x = torch.arange(8.0).reshape(2, 4) - 3.0
    t.warm(x)
    net.eval()
    t.call(x)
    t.call(x)
    net.train()
    t.call(x)
    net.train(False)
    for _ in range(6):
        t.call(x)
    t.state("training", net.training)
