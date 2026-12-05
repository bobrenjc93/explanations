"""The function computes with the value of an enum member and with an IntEnum member itself."""
import enum

import torch

KIND = "enum-dataclass"


class Gain(enum.Enum):
    LOW = 0.5
    UNITY = 1.0
    HIGH = 4.0


class Taps(enum.IntEnum):
    ONE = 1
    TWO = 2
    THREE = 3


class Amp:
    def __init__(self):
        self.gain = Gain.UNITY
        self.taps = Taps.TWO


amp = Amp()


def fn(x):
    y = x * amp.gain.value
    for s in range(amp.taps):
        y = y + torch.roll(x, s)
    y = y - amp.taps * 2
    return torch.relu(y)


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    amp.gain = Gain.HIGH
    t.call(x)
    t.call(x)
    amp.taps = Taps.THREE
    t.call(x)
    amp.gain = Gain.LOW
    t.call(x)
    amp.taps = Taps.ONE
    for _ in range(5):
        t.call(x)
