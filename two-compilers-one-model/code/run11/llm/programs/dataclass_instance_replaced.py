"""An object holds a frozen dataclass instance: the field is given another instance made with dataclasses.replace."""
import dataclasses

import torch

KIND = "enum-dataclass"


@dataclasses.dataclass(frozen=True)
class Window:
    lo: float
    hi: float
    gain: float = 1.0


class Stage:
    def __init__(self):
        self.window = Window(-1.0, 4.0)


stage = Stage()


def fn(x):
    w = stage.window
    y = x * 2.0 - 5.0
    y = torch.clamp(y, w.lo, w.hi)
    y = y * w.gain
    return y + w.hi


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    stage.window = dataclasses.replace(stage.window, hi=1.0)
    t.call(x)
    t.call(x)
    stage.window = dataclasses.replace(stage.window, gain=-2.0)
    t.call(x)
    stage.window = Window(-4.0, 9.0)
    t.call(x)
    stage.window = dataclasses.replace(stage.window, lo=0.0, hi=4.0)
    for _ in range(5):
        t.call(x)
