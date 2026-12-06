"""The dict itself is replaced on the object that holds it (same keys, other values; then other keys)."""
import torch

KIND = "dict"


class Holder:
    def __init__(self):
        self.table = {"a": 1.0, "b": 4.0}


holder = Holder()


def fn(x):
    table = holder.table
    y = x * table["a"]
    y = y + table.get("b", 0.0)
    y = y * len(table)
    return torch.relu(y - 12.0)


def schedule(t):
    x = torch.arange(8.0)
    t.warm(x)
    holder.table = {"a": 2.0, "b": 4.0}
    t.call(x)
    t.call(x)
    holder.table = {"a": 2.0}
    t.call(x)
    holder.table = dict(holder.table, b=-2.0, c=0.0)
    t.call(x)
    holder.table = {"b": 4.0, "a": 1.0}
    for _ in range(5):
        t.call(x)
