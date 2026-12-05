"""Launch a compiled step's CUDA graph before Dynamo's guards are evaluated, and take it back if they fail.

    step = ...                               # a function without arguments (its inputs are what it closes over)
    compiled = torch.compile(step, ...)      # replayed by reusable.lean_cudagraph
    ahead = launch_ahead.LaunchAhead(step, compiled)
    out = ahead()                            # what compiled() returns

On every call of a compiled function Dynamo evaluates the guards of its compiled entries; only then the entry's
code runs and the graph is launched. For a decode step the guards (every module and parameter the step walked) are
several hundred microseconds of host time in which the GPU has nothing to do. LaunchAhead turns the order around
WITHOUT evaluating one guard less:

  1. the recording that served the last calls is replayed at once (lean_cudagraph.LeanReplay.launch: only if the
     launch can be taken back bit for bit and the memory it reads and writes is in place);
  2. while the GPU works: the compiled entries of the step's code are read from Dynamo, the first one must be the
     entry this object is armed for, and its guards are evaluated in full by Dynamo's own guard manager
     (entry.guard_manager.root.check, over the same locals Dynamo would pass);
  3. if they hold, the entry's code is run as Dynamo would run it; the graph call inside it finds the launch
     pending, checks the inputs' addresses against the recording as on any call, and takes the launch;
  4. if anything is not as armed (another entry in front, a guard that fails, inputs elsewhere, an exception), the
     launch is taken back exactly (reusable.undo_log) and the call goes the ordinary way: compiled().

A call is launched ahead only when it is an ordinary call (`ordinary_call()`): torch.compile's default stance, no
Dynamo callback active (not inside another compiled region or a trace), no tracing of any kind. Everything else
goes through compiled().

Arming: on an ordinary call that is not armed, if the first entry's guards hold, its code is run in the ordinary
order (guards first) inside lean_cudagraph.watch(). The entry is armed if that call was served by exactly one
replay of one recording that is undoable, and the entry's code calls exactly one compiled graph and resumes nowhere.
What was seen for an entry's code is kept by the code object's identity (the code object is kept beside it; hashing
a code object walks its bytecode).

Assumes: STEP takes no arguments; COMPILED is torch.compile(step, ...) without dynamic=/dynamic_shapes=/fullgraph=
(their work around every call is not done here; with them nothing is ever launched ahead).
"""
import types

import torch
from torch._C._dynamo.eval_frame import get_eval_frame_callback
from torch._dynamo import eval_frame
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._guards import TracingContext
from torch.fx._symbolic_trace import is_fx_symbolic_tracing

from . import lean_cudagraph

MAX_TRIES = 8  # watched calls of one entry that did not show a single replay, before it is left alone


def ordinary_call():
    """Whether torch.compile's wrapper would, right now, do nothing but look the entry up and run it."""
    stance = eval_frame._stance
    return (stance.stance == "default" and stance.backend is None and not stance.skip_guard_eval_unsafe
            and get_eval_frame_callback() is None and not eval_frame._is_eager_on_nested_compile()
            and TracingContext.try_get() is None and not is_fx_symbolic_tracing() and not torch._C._is_tracing()
            and not torch.compiler.is_exporting())


def _innermost(callback):
    while hasattr(callback, "_torchdynamo_orig_backend"):
        callback = callback._torchdynamo_orig_backend
    return callback


def _context(compiled, step):
    """(plain, backend) of torch.compile's wrapper COMPILED: plain if a call of it does no more around STEP than
    set the callback (no dynamic, dynamic_shapes, fullgraph or export)."""
    try:
        cells = dict(zip(compiled.__code__.co_freevars, (c.cell_contents for c in compiled.__closure__)))
        context, callback = cells["self"], cells["callback"]
        plain = (cells["fn"] is step and context._dynamic is None and context._dynamic_shapes is None
                 and not context.fullgraph and not context.export and len(context.enter_exit_hooks) <= 1)
        return plain, _innermost(callback)
    except Exception:
        return False, None


class LaunchAhead:
    def __init__(self, step, compiled):
        self.step, self.compiled = step, compiled
        self.code = step.__code__
        self.names = step.__code__.co_freevars
        self.cells = step.__closure__ or ()
        self.plain, self.backend = _context(compiled, step)
        code = self.code
        if code.co_argcount or code.co_kwonlyargcount or code.co_flags & 0x0C:  # (0x0C: *args or **kwargs)
            self.plain = False
        self.armed = None    # (entry code, guard manager, its root's check, function over the entry code, replay, recording)
        self.seen = {}       # id(entry code) -> [entry code, watched calls that did not arm]
        self.launched = self.taken_back = self.unarmed = self.watched = 0

    def stats(self):
        return {"launched": self.launched, "taken back": self.taken_back, "not armed": self.unarmed,
                "watched": self.watched, "armed": self.armed is not None, "plain": self.plain}

    def _locals(self):
        return {name: cell.cell_contents for name, cell in zip(self.names, self.cells)}

    def __call__(self):
        armed = self.armed
        if armed is None or not ordinary_call():
            return self._unarmed()
        code, manager, check, fn, replay, rec = armed
        if not replay.launch(rec):
            self.armed = None
            return self._unarmed()
        self.launched += 1
        undone = lean_cudagraph.undone()
        try:
            entries = _debug_get_cache_entry_list(self.code)
            if entries:
                entry = entries[0]
                if entry.code is code and entry.guard_manager is manager and check(self._locals()):
                    return fn()
        finally:
            # Not taken by the entry's graph call (the guards failed, another entry is in front, the inputs were
            # elsewhere, an exception): it is taken back here if it was not already, and nothing of the launch is
            # left in the caller's memory. The next call is watched again.
            lean_cudagraph.take_back()
            if lean_cudagraph.undone() != undone:
                self.taken_back += 1
                self.armed = None
        return self.compiled()

    def _unarmed(self):
        self.unarmed += 1
        if self.plain and ordinary_call():
            entries = _debug_get_cache_entry_list(self.code)
            if entries:
                entry = entries[0]
                code = entry.code
                seen = self.seen.get(id(code))
                if seen is None or seen[0] is not code:
                    seen = self.seen[id(code)] = [code, 0]
                if seen[1] < MAX_TRIES and entry.backend is self.backend:
                    manager = entry.guard_manager
                    check = manager.root.check
                    fn = self._function(code)
                    if fn is None:
                        seen[1] = MAX_TRIES
                    elif check(self._locals()):
                        # the ordinary order (guards, then the entry's code), watched
                        self.watched += 1
                        with lean_cudagraph.watch() as served:
                            out = fn()
                        if len(served) == 1 and served[0][1] is not None and served[0][1].undoable:
                            self.armed = (code, manager, check, fn, served[0][0], served[0][1])
                            seen[1] = 0
                        else:
                            seen[1] += 1
                        return out
        return self.compiled()

    def _function(self, code):
        """The entry's code as a function over the step's globals and cells, if it is of the shape that can be
        paired with one recording: the step's own free variables, one compiled graph, no resume function."""
        if code.co_freevars != self.names or code.co_argcount or code.co_kwonlyargcount or code.co_flags & 0x0C:
            return None
        graphs = [n for n in code.co_names if n.startswith("__compiled_fn")]
        if len(graphs) != 1 or any(n.startswith("__resume") for n in code.co_names):
            return None
        step = self.step
        return types.FunctionType(code, step.__globals__, step.__name__, step.__defaults__, step.__closure__)
