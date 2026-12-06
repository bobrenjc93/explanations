"""A code object of its own for a function that is to be compiled.

Dynamo keeps its compiled entries, and their guards, per CODE OBJECT. Two closures made by the same `def` (a step
function built once per cache, say) share one code object, so the entries compiled for the second would stand in
the same list as the first's: every call of either would evaluate the other's guards first, and both would count
against one recompile limit. `own_code(fn)` returns the same function over a copy of its code object, so that
what is compiled for it is kept apart.

(The earlier climbs' `Watch`, which compiled a step again when the dict-tag check was lost, is not rebuilt: the
ninth climb's state does not use the dict-tag check.)"""
import types


def own_code(fn):
    """FN again, as a function whose code object is a copy that nothing else shares."""
    code = fn.__code__.replace(co_name=fn.__code__.co_name)
    if code is fn.__code__:  # (replace() always makes a new object; kept as a check of that)
        raise AssertionError("code.replace() returned the same code object")
    new = types.FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    new.__kwdefaults__ = fn.__kwdefaults__
    new.__dict__.update(fn.__dict__)
    new.__qualname__ = fn.__qualname__
    new.__module__ = fn.__module__
    new.__doc__ = fn.__doc__
    return new
