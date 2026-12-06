"""The function imports a module by name inside its body and reads an attribute of it; the attribute is assigned
on the module found in sys.modules."""
import sys
import types

import torch

KIND = "sys-modules"

helper = types.ModuleType("programs_check_helper_a")
helper.RATE = 2.0
helper.LIMIT = 9.0
sys.modules[helper.__name__] = helper


def fn(x):
    import programs_check_helper_a as h

    y = x * h.RATE
    y = y + 1.0
    y = torch.clamp(y, max=h.LIMIT)
    return y - x


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    sys.modules["programs_check_helper_a"].RATE = 0.5
    t.call(x)
    t.call(x)
    sys.modules["programs_check_helper_a"].LIMIT = 2.0
    t.call(x)
    setattr(sys.modules["programs_check_helper_a"], "RATE", 4.0)
    t.call(x)
    helper.LIMIT = 9.0
    for _ in range(5):
        t.call(x)
