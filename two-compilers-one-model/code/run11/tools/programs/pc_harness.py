"""The programs check: the neutral form of a program, and what one run of a program records.

A PROGRAM is one Python file (tasksrc/programs/README.md is the text for whoever reads the programs):

    KIND = "global-rebound"          # which kind of change it makes (KINDS below)
    def fn(x): ...                   # THE FUNCTION: the adapter of a side compiles it once, before the schedule
    def schedule(t):                 # the calls, and the changes between them, as straight-line code
        x = torch.arange(12.0).reshape(3, 4)
        t.warm(x)                    # fn(x), WARM times: afterwards the compiler holds compiled code
        ...the change...
        t.call(x)                    # one call of fn; its result (or the type of what it raises) is recorded
        t.state("x", x)              # anything else that must be equal: state the calls left behind

No compiler is named in a program. A run of a program is: a FRESH COPY of the file's module (so of its globals,
classes and objects), ``fn`` handed to an adapter (the function as written; ``torch.compile``; ``torch.vm``; a fake),
``schedule(t)`` run to its end, and the list of records it made. The reference is the same file run with the function
as written in ANOTHER PROCESS (a fork of the worker taken before anything of the program or of a compiler ran), so
nothing a program changes for the whole process (a library function, the default dtype, a global hook) reaches the
other copy. Two runs are equal when their records are equal: snap() below is what "equal" means.
"""
import dataclasses
import enum
import os
import re
import sys
import types

WARM = 30  # calls of one t.warm(): torch.vm traces regions on call 24 (vm.passes.Regions.at) and a region runs from 25

# kind -> (the fake adapter that must get a program of this kind wrong, what changes between two calls)
KINDS = {
    "global-rebound": ("exact", "a global of the function's module is rebound (or deleted, or shadows a builtin)"),
    "global-mutated": ("exact", "an object a global names is changed in place"),
    "module-attr": ("exact", "an attribute of an nn.Module that is no tensor is edited"),
    "param-inplace": ("exact", "a parameter is updated in place"),
    "param-data": ("exact", "a parameter is written through .data"),
    "param-replaced": ("exact", "a parameter is replaced by a new nn.Parameter"),
    "buffer-replaced": ("exact", "a buffer is replaced (or written, or registered again)"),
    "submodule": ("exact", "a submodule is replaced, added or removed"),
    "train-eval": ("exact", "train() / eval() on the module or on a part of it"),
    "hooks": ("exact", "forward hooks and pre-hooks are registered and removed (module, submodule, all modules)"),
    "dict": ("exact", "a dict entry is changed, added or removed, or the dict is replaced"),
    "list-tuple": ("exact", "a list or tuple attribute changes in length or content"),
    "object-attr": ("exact", "an attribute of a plain object is set, added or deleted"),
    "class-reassigned": ("exact", "an object's __class__ is reassigned"),
    "class-attr": ("exact", "an attribute of a class is set, added or deleted"),
    "class-bases": ("exact", "a class's __bases__ is reassigned"),
    "method-patched": ("exact", "a method is patched on the class or on the instance"),
    "descriptor": ("exact", "a property or another descriptor is added to, changed on or removed from a class"),
    "attr-hooks": ("exact", "a class gains (or loses) __getattr__, __getattribute__ or __setattr__"),
    "defaults": ("exact", "the function's __defaults__ or __kwdefaults__ are reassigned"),
    "closure": ("exact", "a closure cell of the function is rebound (nonlocal)"),
    "code": ("exact", "a function's __code__ is reassigned"),
    "helper-state": ("exact", "a default, a closure variable or an attribute of a helper the function calls"),
    "partial": ("exact", "the contents of a functools.partial"),
    "thread-state": ("exact", "grad mode, autocast, the default dtype or another state of the thread or the process"),
    "arg-shape": ("last", "an argument of another shape"),
    "arg-dtype": ("values", "an argument of another dtype"),
    "arg-requires-grad": ("values", "an argument whose requires_grad differs"),
    "arg-scalar": ("tensors", "a Python scalar argument of another value or type"),
    "arg-alias": ("values", "arguments that share memory with each other or with a tensor the function writes"),
    "arg-inplace": ("identity", "the function writes its inputs in place, or the caller does between two calls"),
    "arg-container": ("last", "an input container of another length or structure"),
    "enum-dataclass": ("exact", "an enum member or a dataclass field"),
    "functional-patch": ("exact", "a function of a library module is replaced on its module"),
    "sys-modules": ("exact", "an attribute of a module found through sys.modules, or the entry itself"),
    "slots": ("exact", "an attribute of an object with __slots__"),
}


def select_tree(tree):
    """Makes ``import torch`` take the package in TREE (a directory with a torch/ package), as a side's
    boot/sitecustomize.py does: the editable build's finder maps every torch module to the build tree, so it is taken
    out and TREE is put first. Nothing is changed when TREE is where torch is imported from anyway. Returns torch."""
    import importlib.util

    tree = os.path.realpath(tree)
    if not os.path.isfile(os.path.join(tree, "torch", "__init__.py")):
        raise SystemExit(f"programs: {tree} has no torch package")
    if "torch" in sys.modules:
        raise SystemExit("programs: torch was imported before a tree was selected")
    spec = importlib.util.find_spec("torch")
    origin = getattr(spec, "origin", None)
    if not origin or os.path.dirname(os.path.dirname(os.path.realpath(origin))) != tree:
        sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
        sys.path.insert(0, tree)
    import torch

    got = os.path.dirname(os.path.dirname(os.path.realpath(torch.__file__)))
    if got != tree:
        raise SystemExit(f"programs: torch was imported from {got}, not from {tree}")
    return torch


def load_program(path):
    """A fresh copy of the program: its file run as a module of its own name (the file's, without .py)."""
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path) as f:
        source = f.read()
    module = types.ModuleType(name)
    module.__file__ = path
    sys.modules[name] = module
    exec(compile(source, path, "exec", dont_inherit=True), module.__dict__)
    problems = []
    if not callable(getattr(module, "fn", None)):
        problems.append("no callable `fn`")
    if not callable(getattr(module, "schedule", None)):
        problems.append("no `schedule(t)`")
    if getattr(module, "KIND", None) not in KINDS:
        problems.append(f"KIND {getattr(module, 'KIND', None)!r} is none of the kinds")
    if problems:
        raise ValueError(f"{path} is no program: " + ", ".join(problems))
    return module


# ---- what "equal" means -------------------------------------------------------------------------------------------

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _type_name(tp):
    return f"{tp.__module__}.{tp.__qualname__}"


def _tensor(v):
    import torch

    t = v.detach()
    head = ("tensor", _type_name(type(v)), str(t.dtype), tuple(t.shape), bool(v.requires_grad))
    if t.layout != torch.strided or t.is_quantized:
        return head + (_ADDRESS.sub("", repr(t)),)
    c = t.cpu().resolve_conj().resolve_neg().contiguous()
    if c.dtype.is_complex:
        c = torch.view_as_real(c).contiguous()
    if c.dtype.is_floating_point:  # every NaN is the same NaN; everything else is compared bit for bit
        c = torch.where(torch.isnan(c), torch.full_like(c, float("nan")), c)
    if c.numel() == 0:
        return head + (b"",)
    return head + (c.reshape(-1).view(torch.uint8).numpy().tobytes(),)


def snap(v, _seen=None):
    """The value as plain data, to be compared with ``==``: its type and structure all the way down, a tensor's
    type, dtype, shape, requires_grad and every element bit for bit (NaN equal to NaN), a float by its bits."""
    import torch

    if v is None or isinstance(v, (bool, int, str, bytes)):
        return (type(v).__name__, v)
    if isinstance(v, float):
        return ("float", "nan" if v != v else v.hex())
    if isinstance(v, complex):
        return ("complex", snap(v.real), snap(v.imag))
    if isinstance(v, torch.Tensor):
        return _tensor(v)
    seen = _seen if _seen is not None else set()
    if id(v) in seen:
        return ("cycle", _type_name(type(v)))
    seen = seen | {id(v)}
    if isinstance(v, enum.Enum):
        return ("enum", _type_name(type(v)), v.name)
    if isinstance(v, tuple) and hasattr(v, "_fields"):
        return ("namedtuple", _type_name(type(v)), tuple((f, snap(x, seen)) for f, x in zip(v._fields, v)))
    if isinstance(v, (tuple, list)):
        return (_type_name(type(v)), tuple(snap(x, seen) for x in v))
    if isinstance(v, dict):
        return (_type_name(type(v)), tuple((snap(k, seen), snap(x, seen)) for k, x in v.items()))
    if isinstance(v, (set, frozenset)):
        return (_type_name(type(v)), tuple(sorted((snap(x, seen) for x in v), key=repr)))
    if isinstance(v, (torch.dtype, torch.device, torch.layout, torch.memory_format, slice, range)):
        return (_type_name(type(v)), repr(v))
    if isinstance(v, (type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType)):
        return ("named", type(v).__name__, getattr(v, "__module__", None), getattr(v, "__qualname__", getattr(v, "__name__", None)))
    if isinstance(v, BaseException):
        return ("exception", _type_name(type(v)))
    if dataclasses.is_dataclass(v):
        return ("dataclass", _type_name(type(v)), tuple((f.name, snap(getattr(v, f.name, None), seen)) for f in dataclasses.fields(v)))
    if isinstance(v, torch.nn.Module):
        return ("module", _type_name(type(v)), v.training, tuple((k, snap(x, seen)) for k, x in v.state_dict().items()))
    state = []
    if hasattr(v, "__dict__"):
        state += [(k, snap(x, seen)) for k, x in vars(v).items()]
    for cls in type(v).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name not in ("__dict__", "__weakref__") and hasattr(v, name):
                state.append((name, snap(getattr(v, name), seen)))
    if state:
        return ("object", _type_name(type(v)), tuple(state))
    return ("repr", _type_name(type(v)), _ADDRESS.sub("", repr(v)))


def _show(s, limit=120):
    """A snapshot in a few words, for a line that says what differed."""
    import torch

    if isinstance(s, tuple) and s and s[0] == "tensor":
        text = f"{s[1].rsplit('.', 1)[-1]} {s[2].replace('torch.', '')}{list(s[3])}" + (" requires_grad" if s[4] else "")
        if isinstance(s[5], bytes) and s[5]:
            try:
                dtype = getattr(torch, s[2].replace("torch.", ""))
                if dtype.is_complex:
                    dtype = torch.empty(0, dtype=dtype).real.dtype
                text += f" {torch.frombuffer(bytearray(s[5]), dtype=dtype).tolist()}"
            except Exception:
                pass
        return text[:limit]
    if isinstance(s, tuple) and len(s) == 2 and s[0] == "float":
        return f"float {s[1] if s[1] == 'nan' else float.fromhex(s[1])!r}"
    if isinstance(s, tuple) and len(s) == 2 and s[0] in ("int", "bool", "str", "NoneType", "bytes"):
        return f"{s[0]} {s[1]!r}"[:limit]
    return repr(s)[:limit]


def difference(a, b, where="result"):
    """None when the two snapshots are equal, else where they first differ, in words (a: the function as written,
    b: the function under the adapter)."""
    if a == b:
        return None
    both = isinstance(a, tuple) and isinstance(b, tuple) and a and b
    if both and a[0] == "tensor" and b[0] == "tensor":
        for i, what in ((1, "type"), (2, "dtype"), (3, "shape"), (4, "requires_grad")):
            if a[i] != b[i]:
                return f"{where}: a tensor's {what}: {a[i]} as written, {b[i]} here"
        return f"{where}: a tensor's values: {_show(a)} as written, {_show(b)} here"
    if both and len(a) == len(b):
        for x, y in zip(a, b):
            if x != y:
                if isinstance(x, tuple) and isinstance(y, tuple):
                    return difference(x, y, where)
                break
    return f"{where}: {_show(a)} as written, {_show(b)} here"


# ---- one run of a program ------------------------------------------------------------------------------------------


class Hooks:
    """What an adapter is told while the schedule runs. The function as written needs none of it."""

    def after_warm(self):
        """Called when the first t.warm() has made its calls: what the adapter holds of compiled code then."""
        return {"compiled": True}

    def at_end(self):
        return {}

    def static(self, tensor):
        """The program declares that ``tensor`` stays at its address."""


class T:
    """What ``schedule(t)`` is given."""

    def __init__(self, fn, hooks, warm=WARM):
        self._fn, self._hooks, self._warm = fn, hooks, warm
        self.records = []  # ("returns", snapshot) | ("raises", type name) | ("state", name, snapshot), in order
        self.messages = {}  # record index -> what was raised, in words (not compared)
        self.calls = 0
        self.first_change = None  # the number of records when the first t.warm() ended
        self.before = None  # what the adapter held of compiled code then

    def call(self, *args, **kwargs):
        """One call of the function. Returns what it returned; where it raised, the exception (its type is what is
        recorded and compared)."""
        self.calls += 1
        try:
            result = self._fn(*args, **kwargs)
        except Exception as e:
            self.messages[len(self.records)] = f"{type(e).__name__}: {e}"[:400]
            self.records.append(("raises", _type_name(type(e))))
            return e
        self.records.append(("returns", snap(result)))
        return result

    def warm(self, *args, **kwargs):
        """The same call WARM times (every one recorded and compared). When the first ``warm`` of a schedule returns,
        the compiler under test must hold compiled code: what follows is "after the first change"."""
        result = None
        for _ in range(self._warm):
            result = self.call(*args, **kwargs)
        if self.first_change is None:
            self.first_change = len(self.records)
            self.before = self._hooks.after_warm()
        return result

    def state(self, name, value):
        """Records a value that must be equal too: state the calls left behind (an input written in place, a
        buffer, a counter, a gradient)."""
        self.records.append(("state", str(name), snap(value)))

    def static(self, tensor):
        """Declares that ``tensor`` stays at its address for the rest of the program (a compiler that has a use
        for the declaration is given it). Returns the tensor."""
        self._hooks.static(tensor)
        return tensor


def run_copy(path, make, warm=WARM):
    """Runs one fresh copy of the program at ``path``. ``make(fn)`` returns (the callable to call, its Hooks);
    ``warm`` is how many calls a t.warm() makes. Returns a dict of plain data: the records, and ``error`` when the
    schedule did not run to its end."""
    import traceback

    import torch

    out = {"records": [], "messages": {}, "calls": 0, "first_change": None, "before": None, "end": None, "error": None, "kind": None}
    t = None
    try:
        torch.manual_seed(0)
        module = load_program(path)
        out["kind"] = module.KIND
        callable_, hooks = make(module.fn)
        t = T(callable_, hooks, warm)
        torch.manual_seed(0)
        module.schedule(t)
        out["end"] = hooks.at_end()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:600]
        out["traceback"] = traceback.format_exc()[-3000:]
    if t is not None:
        out.update(records=t.records, messages=t.messages, calls=t.calls, first_change=t.first_change, before=t.before)
    return out


def compare(ref, got):
    """The verdict of one run against the reference: (outcome, why, detail). ``right``: every record equal.
    ``WRONG``: a record differs, or the run did not come to its end where the reference did. ``undetermined``: the
    run judges nothing (the reference itself failed, or the schedule has no t.warm())."""
    detail = {"calls": got["calls"], "records": len(got["records"]), "first_change": ref["first_change"]}
    if ref["error"]:
        return "undetermined", f"the function as written did not run to the schedule's end: {ref['error']}", detail
    if ref["first_change"] is None:
        return "undetermined", "the schedule has no t.warm(): nothing says when compiled code is held", detail
    if not any(r[0] != "state" for r in ref["records"][ref["first_change"]:]):
        return "undetermined", "the schedule makes no call after its first t.warm()", detail
    for i, (a, b) in enumerate(zip(ref["records"], got["records"])):
        if a != b:
            calls = sum(1 for r in ref["records"][: i + 1] if r[0] != "state")
            where = f"call {calls}" if a[0] != "state" else f"state {a[1]!r} after call {calls}"
            where += " (in the first warm-up)" if i < ref["first_change"] else " (after the first change)"
            if a[0] != b[0]:
                said = {"returns": "returned", "raises": "raised", "state": "compared a state"}
                what = f"{said[a[0]]} {_show(a[-1])} as written, {said[b[0]]} {_show(b[-1])} here"
                if b[0] == "raises" and i in got["messages"]:
                    what += f" ({got['messages'][i]})"
            elif a[0] == "raises":
                what = f"raised {a[1]} as written, {b[1]} here ({got['messages'].get(i, '')})"
            else:
                what = difference(a, b)
            detail.update(differs_at=i, call=calls, after_change=i >= ref["first_change"])
            return "WRONG", f"{where}: {what}", detail
    if got["error"]:
        return "WRONG", f"the schedule did not run to its end here ({got['error']}), and did as written", detail
    if len(ref["records"]) != len(got["records"]):
        return "WRONG", f"{len(got['records'])} records here, {len(ref['records'])} as written", detail
    return "right", "", detail
