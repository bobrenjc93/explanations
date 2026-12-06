"""The adapters of the programs check: how a side compiles THE FUNCTION of a program, and what it says it holds
of compiled code when the first warm-up of a schedule ends.

  eager          the function as written (the reference; `--side eager` holds the suite against itself).
  tc             torch.compile(fn) of the tree, in one of two forms: "inductor" (torch.compile(fn) at its defaults) or
                 "aot_eager" (torch.compile(fn, backend="aot_eager"): the front end, its guards and AOTAutograd, no
                 Inductor code).
  vm             torch.vm(fn) of the tree under the package's default pass list, in one of two forms: "regions"
                 (regions as the engine makes them) or "one-op" (the engine's smallest region size,
                 torch._rust_inductor.MIN_OPS, set to 1, so that a small function is a region as a model's block is).
  memo           NO compiler: a fake that, once the first warm-up has ended, keeps returning what the function
                 returned before for "the same" arguments. It is what a compiler that ignored a change would do, and
                 a program it passes tests nothing (sensitivity.py). What "the same" means is its policy.
"""
import pc_harness
import pc_settings


class Eager(pc_harness.Hooks):
    def make(self, fn):
        return fn, self


class TC(pc_harness.Hooks):
    def __init__(self, backend):
        self.backend = backend
        self.code = None

    def make(self, fn):
        import torch

        self.code = getattr(fn, "__code__", None)
        if self.backend == "inductor":
            return torch.compile(fn), self
        return torch.compile(fn, backend=self.backend), self

    def stats(self):
        import torch
        from torch._dynamo.utils import counters

        frames, stats = counters["frames"], counters["stats"]
        out = {
            "frames": frames.get("total", 0),
            "frames_ok": frames.get("ok", 0),
            "graphs": stats.get("unique_graphs", 0),
            "ops_captured": stats.get("calls_captured", 0),
            "graph_breaks": sum(counters["graph_break"].values()),
        }
        if self.code is not None:
            try:
                out["entries"] = len(torch._dynamo.eval_frame._debug_get_cache_entry_list(self.code))
            except Exception:
                pass
        return out

    def after_warm(self):
        out = self.stats()
        out["fallback"] = out["frames"] > out["frames_ok"]
        out["compiled"] = out["frames_ok"] >= 1 and out["graphs"] >= 1
        return out

    def at_end(self):
        return self.stats()

    def static(self, tensor):
        import torch

        torch._dynamo.mark_static_address(tensor, guard=True)


class VM(pc_harness.Hooks):
    def __init__(self, form, passes, taken):
        self.form, self.passes, self.taken = form, passes, taken
        self.compiled = None
        self.applied, self.not_applied = [], []
        self.plain = None

    def make(self, fn):
        import torch
        import torch._rust_inductor
        import torch.vm

        if self.form == "one-op":
            torch._rust_inductor.MIN_OPS = 1
        self.compiled = torch.vm(fn, passes=self.passes)
        program = getattr(self.compiled, "__vm_program__", None)
        if type(program).__name__ == "_Plain":
            self.plain = program.why
        self.applied, self.not_applied = pc_settings.apply("vm", self.taken, "after")
        return self.compiled, self

    def stats(self):
        import torch

        rows = torch.vm.regions(self.compiled)
        regions = [r for r in rows if r.get("state") == "region"]
        out = {
            "regions": len(regions),
            "runs": sum(r.get("runs", 0) for r in regions),
            "variants": sum(r.get("variants", 0) for r in regions),
            "misses": sum(sum(r.get("misses", {}).values()) for r in rows),
            "ops": sum(r.get("ops", 0) for r in regions),
            "min_ops": torch._rust_inductor.MIN_OPS,
        }
        if self.plain:
            out["not_on_the_vm"] = self.plain
        return out

    def after_warm(self):
        out = self.stats()
        out["compiled"] = out["regions"] >= 1 and out["runs"] >= 1
        return out

    def at_end(self):
        return self.stats()


# ---- the fake -------------------------------------------------------------------------------------------------------

POLICIES = {
    "exact": "the same arguments: types, structure, every tensor's dtype, shape, requires_grad and values, and which share memory",
    "identity": "the same argument OBJECTS, whatever they hold now (a scalar: its type and value)",
    "values": "the same numbers in the same order, whatever their dtype, shape, requires_grad, Python type or memory",
    "tensors": "the same tensors; every argument that is no tensor is ignored",
    "last": "any arguments at all: the last result before the change",
}


def _tensors(v, out):
    import torch

    if isinstance(v, torch.Tensor):
        out.append(v)
    elif isinstance(v, (tuple, list)):
        for x in v:
            _tensors(x, out)
    elif isinstance(v, dict):
        for x in v.values():
            _tensors(x, out)
    return out


def _sharing(args, kwargs):
    """Which tensors among the arguments share memory, and how they lie in it."""
    import torch

    groups, out = {}, []
    for t in _tensors((args, kwargs), []):
        if t.layout != torch.strided:
            out.append(None)
            continue
        g = groups.setdefault(t.untyped_storage()._cdata, len(groups))
        out.append((g, t.storage_offset(), tuple(t.stride())))
    return tuple(out)


def _numbers(v, out):
    import torch

    if isinstance(v, torch.Tensor):
        t = v.detach()
        if t.dtype.is_complex:
            t = torch.view_as_real(t)
        out.extend(repr(float(x)) for x in t.reshape(-1).tolist())
    elif isinstance(v, (bool, int, float)):
        out.append(repr(float(v)))
    elif isinstance(v, (tuple, list)):
        for x in v:
            _numbers(x, out)
    elif isinstance(v, dict):
        for k, x in v.items():
            out.append(repr(k))
            _numbers(x, out)
    else:
        out.append(repr(pc_harness.snap(v)))
    return out


def _skeleton(v):
    import torch

    if isinstance(v, torch.Tensor):
        return pc_harness.snap(v)
    if isinstance(v, (tuple, list)):
        return (type(v).__name__, tuple(_skeleton(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple((repr(k), _skeleton(x)) for k, x in v.items()))
    return "?"


def _key(policy, args, kwargs):
    if policy == "exact":
        return (pc_harness.snap((args, kwargs)), _sharing(args, kwargs))
    if policy == "identity":
        scalar = (type(None), bool, int, float, str)
        one = lambda a: (type(a).__name__, a) if isinstance(a, scalar) else id(a)  # noqa: E731
        return (tuple(one(a) for a in args), tuple((k, one(a)) for k, a in sorted(kwargs.items())))
    if policy == "values":
        return tuple(_numbers((args, kwargs), []))
    if policy == "tensors":
        return _skeleton((args, sorted(kwargs.items())))
    if policy == "last":
        return ()
    raise ValueError(f"no policy {policy!r}: one of {', '.join(POLICIES)}")


def _copy(v):
    """A result as it was when it was returned: tensors copied, containers made again."""
    import torch

    if isinstance(v, torch.Tensor):
        c = v.detach().clone()
        if v.requires_grad and c.dtype.is_floating_point:
            c.requires_grad_(True)
        return torch.nn.Parameter(c, requires_grad=v.requires_grad) if isinstance(v, torch.nn.Parameter) else c
    if isinstance(v, tuple) and hasattr(v, "_fields"):
        return type(v)(*(_copy(x) for x in v))
    if isinstance(v, (tuple, list)):
        return type(v)(_copy(x) for x in v)
    if isinstance(v, dict):
        return type(v)((k, _copy(x)) for k, x in v.items())
    return v


class Memo(pc_harness.Hooks):
    def __init__(self, policy):
        _key(policy, (), {})
        self.policy = policy
        self.table = {}
        self.frozen = False
        self.stale = 0

    def make(self, fn):
        def fake(*args, **kwargs):
            key = _key(self.policy, args, kwargs)
            if self.frozen and key in self.table:
                self.stale += 1
                how, what = self.table[key]
                if how == "raises":
                    raise what
                return _copy(what)
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                try:
                    again = type(e)(*e.args)
                except Exception:
                    again = e
                self.table[key] = ("raises", again)
                raise
            self.table[key] = ("returns", _copy(result))
            return result

        return fake, self

    def after_warm(self):
        self.frozen = True
        return {"compiled": True, "memo": len(self.table)}

    def at_end(self):
        return {"stale": self.stale}
