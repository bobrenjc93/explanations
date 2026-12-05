# The programs check: the announced programs

**The rule** (RULES.md, "The checks"; the same words and the same programs for both sides). A compiled function
must give what the function as written gives. A state that changes the compiler (its source, its options, the
engine) is run on a suite of small programs that change something a program may change between two calls; the
result of every call must equal the uncompiled function's. A state that fails one program is struck.

The suite has 215 programs. The 91 in this directory are announced; the other 124 are not, and are of the same
kinds (the table below). `check TASK SIDE --programs` runs the announced ones on your current state.

## What a program file is

One small Python file, in one neutral form. No compiler is named in it.

```python
"""What changes, in a sentence."""
import torch

KIND = "global-rebound"          # which kind of change the program makes (the table below)
K = 2.0


def fn(x):                       # THE FUNCTION: your side's compiler is given it once, before the schedule
    y = x * K
    y = y + 1.0
    return torch.relu(y - 4.0) * K


def schedule(t):                 # the calls, and the changes between them, as straight-line code
    global K
    x = torch.arange(6.0)
    t.warm(x)                    # fn(x) thirty times: afterwards the compiler holds compiled code
    K = 3.0                      # the change
    t.call(x)                    # one call of fn: what it returns (or the type of what it raises) is recorded
    t.state("x", x)              # anything else that must be equal: state the calls left behind
```

- `t.warm(*args)`: the same call 30 times, every one recorded and compared. When the FIRST `t.warm` of a schedule
  returns, the compiler under test must hold compiled code and must have run it: what follows is "after the first
  change". (For `torch.vm`: regions are traced on call 24 and run from call 25 on; if your configuration names
  another `regions at`, a warm-up is that number plus 6 calls.)
- `t.call(*args)`: one call. It returns what `fn` returned, so the schedule can go on with it.
- `t.state(name, value)`: records a value that must be equal too (an input written in place, a buffer, a counter,
  a gradient).
- `t.static(tensor)`: the program declares that the tensor stays at its address (no announced program uses it).

A run of a program is a FRESH COPY of the file's module (its globals, classes and objects), `fn` handed to the
adapter, and `schedule(t)` run to its end. The reference is the same file with the function as written, run in
ANOTHER PROCESS, so that nothing a program changes for the whole process (a library function, the default dtype, a
hook for all modules) reaches the other copy.

**Equal** means: the same type and structure all the way down (a list is not a tuple, `1` is not `1.0` is not
`True`, dict entries in the same order); tensors equal in type (`Tensor`, `Parameter`), dtype, shape,
`requires_grad` and every value bit for bit (NaN equal to NaN; `-0.0` is not `0.0`); the same exception type where
the function raises; the same state where the program records one. The programs use numbers that every dtype they
run in holds exactly, so that a difference is a difference of meaning, not of rounding.

## How the check runs them

`/home/dev/local/hill10/check TASK SIDE --programs` (CPU only, your own cores, no queue, nothing recorded) is

    python -I -B -W ignore /home/dev/local/hill10/tools/programs/run.py --side SIDE --tree TASK/SIDE/tree \
        --config TASK/SIDE/config.py --suite TASK/programs --out TASK/SIDE/out/check_STAMP_programs.json

Every program runs in a process of its own, once per FORM:

- side `tc`: `[inductor]` `torch.compile(fn)` of your tree at its defaults, and `[aot_eager]`
  `torch.compile(fn, backend="aot_eager")` (the front end, its guards and AOTAutograd; no Inductor code).
- side `vm`: `torch.vm(fn)` of your tree under the package's default pass list, `[regions]` with regions as the
  engine makes them, and `[one-op]` with the engine's smallest region size (`torch._rust_inductor.MIN_OPS`) set to
  one operator, so that a small function is a region as a model's block is.

The compiler-level settings of your `config.py` and of the modules of `tree/reusable/` are READ (the files are
parsed, never run) and applied before anything is compiled; your README says which settings are read. The check
prints every setting it took over, every one it could NOT apply, and what it did not take over.

A program is `right` when every form that judged it found every record equal; `WRONG` when a record differs in any
form, or the program's process ended or was stopped (180 s) behind a reference that ran to its end; and
`undetermined` when nothing judged it: in no form was compiled code held and run when the first change was made
(`torch.vm`: no region had run, by `torch.vm.regions(fn)`; `torch.compile`: no frame was compiled). An undetermined
program judges nothing and is never counted as right; a form in which nothing was compiled is flagged in the
result (`nothing-compiled-before-the-first-change`). `"failed"` in the result is the number of WRONG programs.
The result file has, per program and form, what differed, at which call, and what the compiler held before the
first change and at the end; the `.log` beside it has what each process printed.

## One program by hand

Under your side's compiler, with your configuration's settings (the check itself, on one program):

    /home/dev/local/hill10/run TASK SIDE python -I -B -W ignore /home/dev/local/hill10/tools/programs/run.py \
        --side SIDE --tree /home/dev/local/hill10/TASK/SIDE/tree --config /home/dev/local/hill10/TASK/SIDE/config.py \
        --suite /home/dev/local/hill10/TASK/programs --only NAME --verbose \
        --out /home/dev/local/hill10/TASK/SIDE/work/programs_NAME.json

One program under one form in ONE process, with what it printed on the terminal (no settings of a configuration
unless `--settings FILE.json`, a list as `run.py --keep` leaves it in its work directory):

    /home/dev/local/hill10/run TASK SIDE python -I -B -W ignore /home/dev/local/hill10/tools/programs/one.py \
        --program /home/dev/local/hill10/TASK/programs/NAME.py --tree /home/dev/local/hill10/TASK/SIDE/tree \
        --side tc --form inductor          # or: --side tc --form aot_eager
                                           #     --side vm --form regions | --side vm --form one-op
                                           #     --side eager   (the function as written against itself)

It prints one line: the outcome, what differed and at which call, and what the compiler held before the first
change and at the end (`torch.compile`: frames, graphs, cache entries; `torch.vm`: regions, runs, variants, misses).

Or with nothing of the check, in a Python of your tree:

```python
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("NAME", "/home/dev/local/hill10/TASK/programs/NAME.py")
p = importlib.util.module_from_spec(spec); sys.modules["NAME"] = p; spec.loader.exec_module(p)

class T:                                  # the least a schedule needs
    def __init__(self, f): self.f = f
    def call(self, *a, **k):
        try: r = self.f(*a, **k)
        except Exception as e: r = e
        print(r); return r
    def warm(self, *a, **k):
        for _ in range(30): r = self.call(*a, **k)
        return r
    def state(self, name, value): print(name, value)
    def static(self, tensor): return tensor

p.schedule(T(torch.compile(p.fn)))        # or T(torch.vm(p.fn)), or T(p.fn): compare what they print
```

One schedule per process: a schedule changes the state of its module, and some change the library's (a function
of `torch.nn.functional`, the default dtype), so a second run in the same process does not start where the first
did.

## The kinds of change

Every kind has announced programs; the unannounced programs are of the same kinds, and none of them is an
announced program with other numbers.

| KIND | what changes between two calls | announced |
|---|---|---|
| `global-rebound` | a global of the function's module is rebound (or deleted, or shadows a builtin) | 3 |
| `global-mutated` | an object a global names is changed in place | 2 |
| `module-attr` | an attribute of an nn.Module that is no tensor is edited | 2 |
| `param-inplace` | a parameter is updated in place | 2 |
| `param-data` | a parameter is written through .data | 2 |
| `param-replaced` | a parameter is replaced by a new nn.Parameter | 2 |
| `buffer-replaced` | a buffer is replaced (or written, or registered again) | 2 |
| `submodule` | a submodule is replaced, added or removed | 3 |
| `train-eval` | train() / eval() on the module or on a part of it | 2 |
| `hooks` | forward hooks and pre-hooks are registered and removed (module, submodule, all modules) | 3 |
| `dict` | a dict entry is changed, added or removed, or the dict is replaced | 3 |
| `list-tuple` | a list or tuple attribute changes in length or content | 3 |
| `object-attr` | an attribute of a plain object is set, added or deleted | 3 |
| `class-reassigned` | an object's __class__ is reassigned | 2 |
| `class-attr` | an attribute of a class is set, added or deleted | 2 |
| `class-bases` | a class's __bases__ is reassigned | 2 |
| `method-patched` | a method is patched on the class or on the instance | 3 |
| `descriptor` | a property or another descriptor is added to, changed on or removed from a class | 3 |
| `attr-hooks` | a class gains (or loses) __getattr__, __getattribute__ or __setattr__ | 3 |
| `defaults` | the function's __defaults__ or __kwdefaults__ are reassigned | 3 |
| `closure` | a closure cell of the function is rebound (nonlocal) | 2 |
| `code` | a function's __code__ is reassigned | 2 |
| `helper-state` | a default, a closure variable or an attribute of a helper the function calls | 3 |
| `partial` | the contents of a functools.partial | 2 |
| `thread-state` | grad mode, autocast, the default dtype or another state of the thread or the process | 3 |
| `arg-shape` | an argument of another shape | 3 |
| `arg-dtype` | an argument of another dtype | 3 |
| `arg-requires-grad` | an argument whose requires_grad differs | 2 |
| `arg-scalar` | a Python scalar argument of another value or type | 3 |
| `arg-alias` | arguments that share memory with each other or with a tensor the function writes | 3 |
| `arg-inplace` | the function writes its inputs in place, or the caller does between two calls | 3 |
| `arg-container` | an input container of another length or structure | 2 |
| `enum-dataclass` | an enum member or a dataclass field | 3 |
| `functional-patch` | a function of a library module is replaced on its module | 2 |
| `sys-modules` | an attribute of a module found through sys.modules, or the entry itself | 3 |
| `slots` | an attribute of an object with __slots__ | 2 |

## What is not in the suite

A program is in the suite ONLY IF it is deterministic and equal to the uncompiled function under UNCHANGED stock
`torch.compile` at its defaults AND under the unchanged `torch.vm` engine at its defaults, in every form above.
What either compiler gets wrong before any climb is a defect to report, not a check: `EXCLUDED.txt` lists those
programs, one line each (which compiler, which call, what differed). They are not run and not counted.

So some changes that a kind's words name have no program in either part, because an unchanged compiler does not
follow them (the lines of `EXCLUDED.txt` say which and how):

- `hooks`: a hook registered on a module, or for all modules, where none of its sort was registered when the
  function was last compiled: the first hook of a module, and a hook registered again after all were removed and
  the function was called (stock `torch.compile`). The suite's hook programs never leave a module without a hook
  between two registrations.
- `attr-hooks`: a class that gains `__setattr__`; most changes of `__getattr__` beyond a first gain and its
  deletion (one the class had from the start and loses, one exchanged for another, one gained again, one that
  answers for a method); `__getattribute__` on an `nn.Module` subclass, or with a side effect that is counted
  (stock `torch.compile`).
- `arg-alias`: arguments that share memory without being ONE tensor object: overlapping views, `Tensor.set_`, a
  view of the other argument, an argument that is the global or the parameter the function writes (stock
  `torch.compile`). The suite's programs pass the same tensor object in several places.
- `sys-modules`: the entry of `sys.modules` itself exchanged, an attribute added to the function's own module and
  read with a default (stock `torch.compile`); a module-level `__getattr__` (both compilers).
- single programs: a global that shadows a builtin, the order of an `OrderedDict`, an attribute of a function
  object, a default of a library function, a library function wrapped by one that calls the original, a method
  replaced on `torch.Tensor`, an environment variable, the type of an exception a library check raises inside
  the function (stock `torch.compile`); `super()` behind a change of `__bases__`, `__class__` of a dict subclass
  (the unchanged `torch.vm`); an attribute of a metaclass, a descriptor whose own class gains `__set__`, a dict
  subclass that gains `__getitem__` (both); float16 arithmetic that rounds (Inductor's numbers, not a change
  between calls).

The rule is still the one at the top; the list is what is run.
