"""The attribute is changed on the base class and read through an instance of a subclass two levels down."""
import torch

KIND = "class-attr"


class Root:
    gain = 3.0
    taps = (1, 2)


class Middle(Root):
    pass


class Leaf(Middle):
    def run(self, v):
        y = v * self.gain
        for s in self.taps:
            y = y + torch.roll(v, s)
        return y


leaf = Leaf()


def fn(x):
    y = leaf.run(x)
    y = y - 10.0
    return torch.relu(y) + torch.relu(-y) * 0.5


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    Root.gain = 1.0
    t.call(x)
    t.call(x)
    Root.taps = (3,)
    t.call(x)
    Middle.gain = -2.0
    t.call(x)
    del Middle.gain
    Root.taps = ()
    for _ in range(5):
        t.call(x)
