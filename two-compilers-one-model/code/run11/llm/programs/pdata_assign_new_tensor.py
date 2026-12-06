"""A parameter's .data is assigned a new tensor of the same shape."""
import torch

KIND = "param-data"

lin = torch.nn.Linear(2, 2)
lin.weight.data = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
lin.bias.data = torch.tensor([0.5, -0.5])


def fn(x):
    y = lin(x)
    y = torch.relu(y - 2.0)
    return y * 2.0 + x


def schedule(t):
    x = torch.arange(6.0).reshape(3, 2) - 2.0
    t.warm(x)
    lin.weight.data = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    t.call(x)
    t.call(x)
    lin.bias.data = torch.tensor([4.0, 4.0])
    t.call(x)
    lin.weight.data = lin.weight.data * -2.0
    for _ in range(6):
        t.call(x)
