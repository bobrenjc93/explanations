"""torch.compile with the inductor backend in mode="reduce-overhead" (CUDA graphs). The outputs of a CUDA graph
live in memory the next call overwrites, so they are cloned on the way out: the caller gets tensors of its own,
as from eager. Dynamo's recursive dict-tag check is on: the guards below an nn.Module are skipped while the
version tags of its dicts are unchanged (any attribute assignment changes them)."""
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
    torch._dynamo.config.use_recursive_dict_tags_for_guards = True

    def call(*args, **kwargs):
        return model(*args, **kwargs)

    compiled = torch.compile(call, mode="reduce-overhead")

    def fn(*args, **kwargs):
        return _own(compiled(*args, **kwargs))

    return fn
