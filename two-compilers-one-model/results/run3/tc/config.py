"""torch.compile with the inductor backend in mode="reduce-overhead" (CUDA graphs). The outputs of a CUDA graph
live in memory the next call overwrites, so they are cloned on the way out: the caller gets tensors of its own,
as from eager."""
import torch


def _own(out):
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, (list, tuple)):
        return type(out)(_own(o) for o in out)
    if isinstance(out, dict):
        return {k: _own(v) for k, v in out.items()}
    return out


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    compiled = torch.compile(call, mode="reduce-overhead")

    def fn(*args, **kwargs):
        return _own(compiled(*args, **kwargs))

    return fn
