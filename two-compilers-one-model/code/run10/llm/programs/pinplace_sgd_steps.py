"""Between two calls the result is differentiated and torch.optim.SGD steps the parameters."""
import torch

KIND = "param-inplace"

lin = torch.nn.Linear(3, 2)
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.0]]))
    lin.bias.copy_(torch.tensor([0.0, 1.0]))
opt = torch.optim.SGD(lin.parameters(), lr=0.5)


def fn(x):
    y = lin(x)
    y = y * 2.0
    return torch.relu(y) + y


def schedule(t):
    x = torch.arange(6.0).reshape(2, 3) - 2.0
    t.warm(x)
    for _ in range(3):
        out = t.call(x)
        opt.zero_grad()
        out.sum().backward()
        t.state("grad", lin.weight.grad)
        opt.step()
        t.state("weight", lin.weight)
    for _ in range(5):
        t.call(x)
