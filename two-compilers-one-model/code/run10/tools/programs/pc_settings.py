"""The compiler-level settings of a side's state, READ from its config.py and the modules of tree/reusable/ (the
source is parsed, never run: build() needs the task's model) and applied to the compiler before a program is
compiled. What the side's README says is read:

  tc   every assignment of a Python literal to an attribute of torch._dynamo.config, torch._inductor.config or
       torch._functorch.config (`torch._dynamo.config.NAME = True`; `setattr(torch._dynamo.config, "NAME", True)`),
       wherever it stands.
  vm   the literal keyword arguments of a `configure(...)` call that name a pass of the default list
       (`regions={"at": 3}`); an assignment of a literal to an attribute of torch.vm, torch._rust_inductor or
       torch._rust; a setter of torch._rust called with literals (`torch._rust._set_cfg_region_reads(False)`).

Everything else that speaks to the compiler is listed as NOT taken over (the arguments of torch.compile, a
.patch(...), a value that is no literal, a pass list, Effects, PureCalls(pure=...), take_write, merge_across,
kernels): the check does not see it. read() needs no torch; apply() runs in the process that compiles.
"""
import ast
import os

TC_MODULES = ("torch._dynamo.config", "torch._inductor.config", "torch._functorch.config")
VM_MODULES = ("torch._rust_inductor", "torch._rust", "torch.vm")
CFG_EDITS = ("take_write", "leave_write", "merge_across", "merge_blocks")


def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None


class _Reader(ast.NodeVisitor):
    def __init__(self, side, label, source, tree):
        self.side, self.label, self.source = side, label, source
        self.taken, self.not_taken = [], []
        self.alias = {}
        for _ in range(3):  # names of modules: imports, and names assigned from them (to a fixed point, about)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.asname:
                            self.alias[a.asname] = a.name
                        else:
                            self.alias[a.name.split(".")[0]] = a.name.split(".")[0]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    for a in node.names:
                        self.alias[a.asname or a.name] = f"{node.module}.{a.name}"
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    r = self.resolve(node.value)
                    if r and r.split(".")[0] in ("torch", "os"):
                        self.alias[node.targets[0].id] = r
        self.scope = [None]
        self.vm_calls = {}  # the function a torch.vm(...) call stands in -> its first line
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            lines = [c.lineno for c in ast.walk(fn) if isinstance(c, ast.Call) and self.resolve(c.func) in ("torch.vm", "torch.vm.vm")]
            if lines:
                self.vm_calls[fn] = min(lines)

    def resolve(self, node):
        """The dotted name a Name or an Attribute chain stands for, or None."""
        if isinstance(node, ast.Name):
            return self.alias.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self.resolve(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    def text(self, node):
        seg = ast.get_source_segment(self.source, node) or ast.dump(node)
        seg = " ".join(seg.split())
        return f"{self.label}:{node.lineno}: {seg if len(seg) <= 150 else seg[:147] + '...'}"

    def take(self, node, **setting):
        self.taken.append(dict(setting, where=self.text(node)))

    def leave(self, node, why):
        line = f"{self.text(node)}  [{why}]"
        if line not in self.not_taken:
            self.not_taken.append(line)

    def split(self, dotted, modules):
        for m in modules:
            if dotted.startswith(m + "."):
                return m, dotted[len(m) + 1:]
        return None, None

    def visit_FunctionDef(self, node):
        self.scope.append(node)
        self.generic_visit(node)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def target(self, node, target, value):
        if isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self.target(node, t, None)
            return
        if isinstance(target, ast.Subscript) and self.resolve(target.value) == "os.environ":
            ok, key = _literal(target.slice)
            if ok and isinstance(key, str) and key.startswith(("TORCH", "PYTORCH")):
                self.leave(node, "an environment variable: the check runs in its own environment")
            return
        dotted = self.resolve(target)
        if not dotted:
            return
        module, name = self.split(dotted, TC_MODULES if self.side == "tc" else VM_MODULES)
        if not module:
            return
        ok, v = _literal(value) if value is not None else (False, None)
        if ok:
            self.take(node, kind="assign", module=module, name=name, value=repr(v))
        else:
            self.leave(node, "a value that is not a literal")

    def visit_Assign(self, node):
        for t in node.targets:
            self.target(node, t, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.target(node, node.target, node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self.target(node, node.target, None)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if self.side == "vm" and isinstance(node.ctx, ast.Load) and self.resolve(node) in ("torch.vm.FAST", "torch.vm.passes.static_parameters"):
            self.leave(node, "a lowering of the stock fast list: the check runs the default passes, regions as traced")
        self.generic_visit(node)

    def visit_Call(self, node):
        dotted = self.resolve(node.func)
        literal_args = all(_literal(a)[0] for a in node.args) and all(k.arg and _literal(k.value)[0] for k in node.keywords)
        if isinstance(node.func, ast.Name) and node.func.id == "setattr" and len(node.args) == 3 and not node.keywords:
            module = self.resolve(node.args[0])
            ok, name = _literal(node.args[1])
            modules = TC_MODULES if self.side == "tc" else VM_MODULES
            if module in modules and ok and isinstance(name, str):
                ok, v = _literal(node.args[2])
                if ok:
                    self.take(node, kind="assign", module=module, name=name, value=repr(v))
                else:
                    self.leave(node, "a value that is not a literal")
        elif self.side == "tc" and dotted:
            if dotted in ("torch.compile", "torch._dynamo.optimize", "torch.compiler.compile"):
                options = [k.arg or "**" for k in node.keywords] + (["a second positional argument"] if len(node.args) > 1 else [])
                if options:
                    self.leave(node, f"the arguments of torch.compile ({', '.join(options)})")
            elif dotted.endswith(".patch") and dotted[: -len(".patch")] in TC_MODULES:
                self.leave(node, "a .patch(...)")
            elif self.split(dotted, TC_MODULES)[0]:
                self.leave(node, "a call on a configuration module")
            elif dotted.startswith(("torch._dynamo.", "torch.compiler.", "torch._inductor.", "torch._functorch.")):
                self.leave(node, "a declaration to the compiler, or a call of its API")
        elif self.side == "vm" and dotted:
            if dotted == "torch.vm.configure":
                for k in node.keywords:
                    ok, v = _literal(k.value) if k.arg else (False, None)
                    if ok:
                        self.take(node, kind="configure", name=k.arg, value=repr(v))
                    else:
                        self.leave(node, f"configure({k.arg or '**'}=...): a value that is not a literal")
            elif dotted in ("torch.vm", "torch.vm.vm"):
                if any(k.arg == "passes" for k in node.keywords):
                    self.leave(node, "the pass list itself: the check runs the default list with the settings taken over")
            elif dotted.startswith("torch._rust."):
                name = dotted[len("torch._rust."):]
                if name.startswith(("_set_", "set_")) and literal_args:
                    first = self.vm_calls.get(self.scope[-1])
                    self.take(node, kind="setter", name=name, args=repr([ast.literal_eval(a) for a in node.args]),
                              kwargs=repr({k.arg: ast.literal_eval(k.value) for k in node.keywords}),
                              when="after" if first is not None and node.lineno > first else "before")
                else:
                    self.leave(node, "a call of torch._rust that is no setter with literal arguments")
            elif dotted.startswith(("torch.vm.", "torch._rust_inductor.")):
                self.leave(node, "a pass, a lowering, a kernel or a promise about the task's program")
        if self.side == "vm" and isinstance(node.func, ast.Attribute) and node.func.attr in CFG_EDITS and not dotted:
            self.leave(node, "a cfg edit: a promise about the task's program")
        self.generic_visit(node)


def read(side, config, tree):
    """(taken, not_taken): the settings found in ``config`` and in every module of ``tree``/reusable/. ``taken`` is
    a list of dicts (JSON data; a value is the repr of its literal), ``not_taken`` a list of lines."""
    files = [("config.py", config)] if config else []
    reusable = os.path.join(tree, "reusable") if tree else None
    if reusable and os.path.isdir(reusable):
        for root, dirs, names in os.walk(reusable):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for n in sorted(names):
                if n.endswith(".py"):
                    path = os.path.join(root, n)
                    files.append((os.path.relpath(path, tree), path))
    taken, not_taken = [], []
    for label, path in files:
        try:
            with open(path) as f:
                source = f.read()
            parsed = ast.parse(source, path)
        except (OSError, SyntaxError, ValueError) as e:
            not_taken.append(f"{label}: could not be read as Python ({type(e).__name__}: {e})  [nothing of this file is taken over]")
            continue
        reader = _Reader(side, label, source, parsed)
        reader.visit(parsed)
        taken += reader.taken
        not_taken += reader.not_taken
    return taken, not_taken


def _walk(module, name):
    import importlib

    obj = importlib.import_module(module)
    parts = name.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    return obj, parts[-1]


def _line(s):
    return s["where"]


def vm_passes(taken):
    """The pass list of the programs check for side vm: the package's default list with the configure() settings
    that name one of its passes. Returns (passes, applied, not_applied, not_taken)."""
    import torch
    import torch.vm

    passes = torch.vm.DEFAULT_PASSES
    names = {torch.vm._pass_name(p) for p in passes}
    applied, not_applied, not_taken = [], [], []
    for s in taken:
        if s["kind"] != "configure":
            continue
        if s["name"] not in names:
            not_taken.append(f"{_line(s)}  [configure({s['name']}=...) names no pass of the default list]")
            continue
        try:
            passes = torch.vm.configure(passes, **{s["name"]: ast.literal_eval(s["value"])})
            applied.append(f"{_line(s)}  -> configure(DEFAULT_PASSES, {s['name']}={s['value']})")
        except Exception as e:
            not_applied.append(f"{_line(s)}: {type(e).__name__}: {e}")
    return passes, applied, not_applied, not_taken


def apply(side, taken, when="before"):
    """Applies the assignments (and for vm the setters that stand ``when`` the function is put on the VM: "before"
    or "after"). Returns (applied, not_applied): lines."""
    applied, not_applied = [], []
    for s in taken:
        try:
            if s["kind"] == "assign" and when == "before":
                obj, last = _walk(s["module"], s["name"])
                if side == "tc" and not hasattr(obj, last):
                    raise AttributeError(f"{s['module']} has no {s['name']}")
                setattr(obj, last, ast.literal_eval(s["value"]))
                applied.append(f"{_line(s)}  -> {s['module']}.{s['name']} = {s['value']}")
            elif s["kind"] == "setter" and s["when"] == when:
                import torch

                getattr(torch._rust, s["name"])(*ast.literal_eval(s["args"]), **ast.literal_eval(s["kwargs"]))
                applied.append(f"{_line(s)}  -> torch._rust.{s['name']}(...) {when} the function is put on the VM")
        except Exception as e:
            not_applied.append(f"{_line(s)}: {type(e).__name__}: {e}")
    return applied, not_applied
