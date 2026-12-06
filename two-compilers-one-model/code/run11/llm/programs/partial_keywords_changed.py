"""The keywords of a functools.partial (a dict that can be written) are changed in place."""
import functools

import torch

KIND = "partial"


def affine(v, scale=1.0, shift=0.0):
    return v * scale + shift


step = functools.partial(affine, scale=2.0)


def fn(x):
    y = step(x)
    y = torch.relu(y - 5.0)
    y = step(y, shift=1.0)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    step.keywords["scale"] = 0.5
    t.call(x)
    t.call(x)
    step.keywords["shift"] = 4.0
    t.call(x)
    del step.keywords["scale"]
    t.call(x)
    step.keywords.update(scale=2.0, shift=0.0)
    for _ in range(5):
        t.call(x)
