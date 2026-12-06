"""Fields of a plain object the function reads are assigned other numbers."""
import torch

KIND = "object-attr"


class Settings:
    def __init__(self):
        self.rate = 2.0
        self.floor = -1.0
        self.ceil = 7.0


cfg = Settings()


def fn(x):
    y = x * cfg.rate
    y = torch.clamp(y, cfg.floor, cfg.ceil)
    y = y - cfg.floor
    return y * 2.0


def schedule(t):
    x = torch.arange(8.0) - 3.0
    t.warm(x)
    cfg.rate = 0.5
    t.call(x)
    t.call(x)
    cfg.ceil = 1.0
    t.call(x)
    cfg.floor = -8.0
    t.call(x)
    cfg.rate, cfg.ceil = 2.0, 7
    for _ in range(5):
        t.call(x)
