"""A Sequential is edited where it is: an item replaced, one appended, one deleted, one inserted."""
import torch

KIND = "submodule"


class Scale(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        return x * self.k


class Shift(torch.nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, x):
        return x + self.b


seq = torch.nn.Sequential(Scale(2.0), Shift(-3.0), torch.nn.ReLU())


def fn(x):
    y = seq(x)
    return y - y.amax()


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    seq[1] = Shift(-7.0)
    t.call(x)
    t.call(x)
    seq.append(Scale(0.5))
    t.call(x)
    del seq[0]
    t.call(x)
    seq.insert(0, Scale(-1.0))
    for _ in range(5):
        t.call(x)
