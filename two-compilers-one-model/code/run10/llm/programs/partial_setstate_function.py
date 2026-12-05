"""__setstate__ gives a functools.partial another function to call (its arguments stay)."""
import functools

import torch

KIND = "partial"


def clip(v, lo, hi):
    return torch.clamp(v, lo, hi)


def fold(v, lo, hi):
    w = torch.where(v > hi, hi * 2.0 - v, v)
    return torch.where(w < lo, lo * 2.0 - w, w)


def stretch(v, lo, hi):
    return (v - lo) * (hi - lo)


bound = functools.partial(clip, lo=-1.0, hi=3.0)


def fn(x):
    y = bound(x * 2.0 - 4.0)
    y = y + 1.0
    y = bound(y * 2.0)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    bound.__setstate__((fold, (), {"lo": -1.0, "hi": 3.0}, None))
    t.call(x)
    t.call(x)
    bound.__setstate__((stretch, (), {"lo": -1.0, "hi": 3.0}, None))
    t.call(x)
    bound.__setstate__((clip, (), {"lo": -1.0, "hi": 3.0}, None))
    for _ in range(6):
        t.call(x)
