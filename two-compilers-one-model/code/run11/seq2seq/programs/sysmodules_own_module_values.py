"""The function reaches its own module through sys.modules[__name__] and reads attributes of it; they are
assigned there with setattr and through the module's __dict__."""
import sys

import torch

KIND = "sys-modules"

SCALE = 2.0
OFFSET = 1.0


def fn(x):
    me = sys.modules[__name__]
    y = x * me.SCALE
    y = y + me.OFFSET
    y = torch.where(y > 8.0, y - 8.0, y)
    return y * 2.0


def schedule(t):
    x = torch.arange(8.0)
    me = sys.modules[__name__]
    t.warm(x)
    setattr(me, "SCALE", 0.5)
    t.call(x)
    t.call(x)
    me.OFFSET = -3.0
    t.call(x)
    me.__dict__["SCALE"] = 3.0
    t.call(x)
    vars(me).update(SCALE=2.0, OFFSET=6.0)
    for _ in range(5):
        t.call(x)
