"""A Dropout that drops everything (p=1): zeros in training mode, the identity in eval mode."""
import torch

KIND = "train-eval"

net = torch.nn.Sequential(torch.nn.Linear(3, 3, bias=False), torch.nn.Dropout(1.0), torch.nn.Hardtanh(-2.0, 6.0))
with torch.no_grad():
    net[0].weight.copy_(torch.tensor([[1.0, 0.0, 2.0], [0.0, -1.0, 1.0], [0.5, 0.5, 0.0]]))
net.eval()


def fn(x):
    y = net(x)
    y = y + x
    return y * 2.0


def schedule(t):
    x = torch.arange(6.0).reshape(2, 3)
    t.warm(x)
    net.train()
    t.call(x)
    t.call(x)
    net.eval()
    t.call(x)
    net[1].train()
    t.call(x)
    net.eval()
    for _ in range(5):
        t.call(x)
