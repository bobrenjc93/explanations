"""Fields of a dataclass instance the function reads are assigned."""
import dataclasses

import torch

KIND = "enum-dataclass"


@dataclasses.dataclass
class Config:
    rate: float = 2.0
    floor: float = -1.0
    rounds: int = 2


cfg = Config()


def fn(x):
    y = x
    for _ in range(cfg.rounds):
        y = y * cfg.rate - 3.0
    y = torch.clamp(y, min=cfg.floor)
    return y - cfg.floor


def schedule(t):
    x = torch.arange(6.0)
    t.warm(x)
    cfg.rate = 0.5
    t.call(x)
    t.call(x)
    cfg.rounds = 1
    t.call(x)
    cfg.floor = -8.0
    t.call(x)
    cfg.rate, cfg.rounds = 2.0, 3
    for _ in range(5):
        t.call(x)
