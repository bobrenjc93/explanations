#!/usr/bin/env python
"""selftest.py: the programs check held against itself: what "equal" means, what is read from a configuration, and
what a run says of programs that are right, wrong, hang, crash or judge nothing.

    python -I -B -W ignore tools/programs/selftest.py --tree TREE [--work DIR] [--keep] [--quick]

TREE: an UNCHANGED tree (stock torch.compile, the unchanged engine). DIR: where the tiny suite and the runs' files go
(default: a temporary directory, removed at the end unless --keep). --quick: without the two compilers (parts 1 to 3).

  1. equal: tensors bit for bit (NaN equal to NaN, -0.0 not equal to 0.0), dtype, shape, requires_grad, the Python
     type of every value, the structure of containers, exception types; where two values first differ, in words.
  2. the verdict of a run against the function as written: right, WRONG with the call, undetermined.
  3. the settings reader on a configuration of each side: what is taken over, what is not, what cannot be applied;
     the warm-up follows a configured `regions at`.
  4. a tiny suite through run.py, as the check runs it, in both isolations: the function as written is right; the
     fake that ignores the change is WRONG behind the first change; a program whose function as written fails, and
     one without t.warm(), are undetermined; a program that hangs is stopped at the timeout and WRONG; a program
     that ends its process is WRONG; neither takes another program down; PATH has "failed", the log is beside it.
  5. the two compilers on the tiny suite: right, with compiled code held and run before the first change in every
     form; a function too small for a region is undetermined under vm and flagged, never right; settings of a
     configuration appear as applied (and one that names nothing as COULD NOT BE APPLIED); the warm-up is as long
     as a configured `regions at` asks.
Prints one line per check; exit status 1 when one fails.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import one  # noqa: E402
import pc_harness  # noqa: E402
import pc_settings  # noqa: E402
import run  # noqa: E402

sys.path.remove(HERE)
FAILED = []


def check(what, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f": {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILED.append(what)


PROGRAMS = {
    "ok_global": '''"""A global is rebound."""
import torch

KIND = "global-rebound"
K = 2.0


def fn(x):
    y = x * K
    y = y + 1.0
    y = torch.relu(y - 4.0)
    return y * K


def schedule(t):
    global K
    x = torch.arange(6.0)
    t.warm(x)
    K = 3.0
    t.call(x)
    t.call(x)
    K = 0.5
    t.call(x)
''',
    "ok_state": '''"""The function writes its argument in place; the argument is compared too."""
import torch

KIND = "arg-inplace"


def fn(x):
    x.mul_(2.0)
    x.sub_(1.0)
    y = x + 3.0
    return torch.relu(y) * 2.0


def schedule(t):
    x = torch.tensor([1.0, 1.0, 1.0, 1.0])
    t.warm(x)
    t.state("x", x)
    x.copy_(torch.tensor([4.0, 0.0, 1.0, 2.0]))
    t.call(x)
    t.state("x", x)
''',
    "ok_raises": '''"""The function raises for some arguments: the exception's type is what is compared."""
import torch

KIND = "arg-scalar"


def fn(x, n):
    if n < 0:
        raise ValueError("negative")
    y = x * n
    y = y + 1.0
    return torch.relu(y - 2.0) * 2.0


def schedule(t):
    x = torch.arange(4.0)
    t.warm(x, 2)
    t.call(x, 3)
    t.call(x, -1)
    t.call(x, 2.5)
''',
    "tiny_one_op": '''"""One operator: no compiler region can be made of it."""
import torch

KIND = "global-rebound"
K = 2.0


def fn(x):
    return x + K


def schedule(t):
    global K
    x = torch.arange(4.0)
    t.warm(x)
    K = 5.0
    t.call(x)
''',
    "bad_reference": '''"""The schedule itself fails: the function as written does not run to its end."""
import torch

KIND = "global-rebound"


def fn(x):
    return x * 2.0 + 1.0


def schedule(t):
    x = torch.arange(4.0)
    t.warm(x)
    raise RuntimeError("the schedule fails")
''',
    "no_warm": '''"""No t.warm(): nothing says when compiled code is held."""
import torch

KIND = "global-rebound"


def fn(x):
    return x * 2.0 + 1.0


def schedule(t):
    t.call(torch.arange(4.0))
''',
    "hangs_when_wrapped": '''"""Sleeps for an hour when the function it is given back is not the function as written."""
import time

import torch

KIND = "global-rebound"


def fn(x):
    return x * 2.0 + 1.0


def schedule(t):
    x = torch.arange(4.0)
    t.warm(x)
    if t._fn is not fn:
        time.sleep(3600)
    t.call(x + 1.0)
''',
    "ends_when_wrapped": '''"""Ends its process when the function it is given back is not the function as written."""
import os

import torch

KIND = "global-rebound"


def fn(x):
    return x * 2.0 + 1.0


def schedule(t):
    x = torch.arange(4.0)
    t.warm(x)
    if t._fn is not fn:
        os._exit(7)
    t.call(x + 1.0)
''',
}
TC_CONFIG = '''"""A configuration of side tc, for the self-test."""
import torch
import torch._dynamo.config as dc
from torch._inductor import config as ic

torch._dynamo.config.verbose = False
dc.recompile_limit = 16
setattr(ic, "fx_graph_cache", False)
torch._dynamo.config.no_such_option_of_the_selftest = True
torch._dynamo.config.guard_nn_modules = bool(len("ab"))


def build(model, example_inputs, cache):
    with torch._dynamo.config.patch(verbose=True):
        pass
    return torch.compile(model, mode="reduce-overhead")
'''
VM_CONFIG = '''"""A configuration of side vm, for the self-test."""
import torch

torch._rust_inductor.MIN_OPS = 3


def build(model, example_inputs, cache):
    passes = torch.vm.configure(torch.vm.DEFAULT_PASSES, regions={"at": 30}, nonesuch={"x": 1})
    torch._rust._set_no_such_thing_of_the_selftest(1)
    f = torch.vm(model, passes=passes)
    torch._rust._set_cfg_region_reads(True)
    return f
'''


def equal(torch):
    print("1. equal")
    s = pc_harness.snap
    t = torch.tensor
    nan = float("nan")
    same = [
        ("a tensor and its copy", t([1.0, 2.5]), t([1.0, 2.5])),
        ("NaN and NaN in a tensor", t([nan, 1.0]), t([float("inf") - float("inf"), 1.0])),
        ("NaN and NaN as floats", nan, float("inf") - float("inf")),
        ("a nested container", {"a": [t([1]), (2, "x", None)]}, {"a": [t([1]), (2, "x", None)]}),
        ("an empty tensor", torch.zeros(0, 3), torch.zeros(0, 3)),
        ("a dtype, a device, a slice", (torch.float16, torch.device("cpu"), slice(1, 2)), (torch.float16, torch.device("cpu"), slice(1, 2))),
        ("two exceptions of one type", ValueError("a"), ValueError("b")),
        ("a view and a copy with the same numbers", torch.arange(6.0)[::2], t([0.0, 2.0, 4.0])),
    ]
    for what, a, b in same:
        check(f"equal: {what}", s(a) == s(b) and pc_harness.difference(s(a), s(b)) is None)
    differ = [
        ("one element", t([1.0, 2.5]), t([1.0, 2.5000002]), "values"),
        ("-0.0 and 0.0", t([0.0]), t([-0.0]), "values"),
        ("float32 and float64", t([1.0]), t([1.0], dtype=torch.float64), "dtype"),
        ("shape (2,) and (1, 2)", t([1.0, 2.0]), t([[1.0, 2.0]]), "shape"),
        ("requires_grad", t([1.0]), t([1.0], requires_grad=True), "requires_grad"),
        ("a Parameter and a Tensor", torch.nn.Parameter(t([1.0])).detach().requires_grad_(), torch.nn.Parameter(t([1.0])), "type"),
        ("a list and a tuple", [1, 2], (1, 2), ""),
        ("1 and 1.0", 1, 1.0, ""),
        ("1 and True", 1, True, ""),
        ("0.0 and -0.0 as floats", 0.0, -0.0, ""),
        ("a dict in another order", {"a": 1, "b": 2}, {"b": 2, "a": 1}, ""),
        ("a list of another length", [t([1.0])], [t([1.0]), t([1.0])], ""),
        ("a tensor and a number", t(1.0), 1.0, ""),
        ("exceptions of two types", ValueError("a"), TypeError("a"), ""),
        ("int64 and int32", t([1]), t([1], dtype=torch.int32), "dtype"),
    ]
    for what, a, b, word in differ:
        d = pc_harness.difference(s(a), s(b))
        check(f"not equal: {what}", s(a) != s(b) and d is not None and word in d, d)


def verdicts():
    print("2. the verdict of a run")
    base = {"messages": {}, "calls": 3, "first_change": 2, "before": {"compiled": True}, "end": {}, "error": None, "kind": "global-rebound"}
    ref = dict(base, records=[("returns", 1), ("returns", 1), ("returns", 2), ("state", "s", 5)])
    c = pc_harness.compare
    check("every record equal: right", c(ref, dict(ref))[0] == "right")
    got = dict(ref, records=[("returns", 1), ("returns", 1), ("returns", 1), ("state", "s", 5)])
    o, why, d = c(ref, got)
    check("a result differs behind the first change: WRONG, call 3", o == "WRONG" and "call 3" in why and d["after_change"], why)
    got = dict(ref, records=[("returns", 1), ("returns", 9), ("returns", 2), ("state", "s", 5)])
    o, why, d = c(ref, got)
    check("a result differs in the warm-up: WRONG, and said to be in the warm-up", o == "WRONG" and "warm-up" in why and not d["after_change"], why)
    got = dict(ref, records=[("returns", 1), ("returns", 1), ("returns", 2), ("state", "s", 6)])
    o, why, _ = c(ref, got)
    check("a state differs: WRONG, the state named", o == "WRONG" and "state 's'" in why, why)
    got = dict(ref, records=[("returns", 1), ("returns", 1), ("raises", "builtins.ValueError"), ("state", "s", 5)], messages={2: "ValueError: x"})
    o, why, _ = c(ref, got)
    check("raises where it returned as written: WRONG", o == "WRONG" and "raised" in why, why)
    refr = dict(ref, records=[("returns", 1), ("returns", 1), ("raises", "builtins.ValueError")])
    gotr = dict(ref, records=[("returns", 1), ("returns", 1), ("raises", "builtins.TypeError")], messages={2: "TypeError: x"})
    check("another exception type: WRONG", c(refr, gotr)[0] == "WRONG")
    check("the same exception type: right", c(refr, dict(refr))[0] == "right")
    check("the run ended early: WRONG", c(ref, dict(ref, records=ref["records"][:3], error="RuntimeError: x"))[0] == "WRONG")
    check("the function as written failed: undetermined", c(dict(ref, error="RuntimeError: x"), dict(ref))[0] == "undetermined")
    check("no t.warm(): undetermined", c(dict(ref, first_change=None), dict(ref))[0] == "undetermined")
    check("no call behind the warm-up: undetermined", c(dict(ref, first_change=3), dict(ref))[0] == "undetermined")


def settings(work, tree):
    print("3. the settings of a configuration")
    tc, vm = os.path.join(work, "tc_config.py"), os.path.join(work, "vm_config.py")
    with open(tc, "w") as f:
        f.write(TC_CONFIG)
    with open(vm, "w") as f:
        f.write(VM_CONFIG)
    taken, not_taken = pc_settings.read("tc", tc, None)
    got = {(s["module"], s["name"], s["value"]) for s in taken if s["kind"] == "assign"}
    want = {("torch._dynamo.config", "verbose", "False"), ("torch._dynamo.config", "recompile_limit", "16"), ("torch._inductor.config", "fx_graph_cache", "False"),
            ("torch._dynamo.config", "no_such_option_of_the_selftest", "True")}
    check("tc: literal assignments are taken over (dotted, through an alias, through setattr)", got == want, str(got ^ want))
    text = "\n".join(not_taken)
    for word in ("not a literal", "arguments of torch.compile (mode)", ".patch(...)"):
        check(f"tc: not taken over: {word}", word in text, text)

    def tried():
        pc_harness.select_tree(tree)
        applied, not_applied = pc_settings.apply("tc", taken, "before")
        import torch._dynamo.config as dc
        import torch._inductor.config as ic

        return applied, not_applied, (dc.verbose, dc.recompile_limit, ic.fx_graph_cache)

    (applied, not_applied, values), how = one.forked(tried)
    check("tc: the assignments are made on the compiler's modules", values == (False, 16, False) and len(applied) == 3, f"{values} {applied}")
    check("tc: an option that does not exist is said, not set", len(not_applied) == 1 and "no_such_option_of_the_selftest" in not_applied[0], str(not_applied))

    taken, not_taken = pc_settings.read("vm", vm, None)
    kinds = sorted((s["kind"], s["name"]) for s in taken)
    want = sorted([("assign", "MIN_OPS"), ("configure", "regions"), ("configure", "nonesuch"), ("setter", "_set_no_such_thing_of_the_selftest"), ("setter", "_set_cfg_region_reads")])
    check("vm: a literal assignment, configure(...) keywords and setters are taken over", kinds == want, str(kinds))
    when = {s["name"]: s["when"] for s in taken if s["kind"] == "setter"}
    check("vm: a setter knows whether it stands before or after torch.vm(...)", when == {"_set_no_such_thing_of_the_selftest": "before", "_set_cfg_region_reads": "after"}, str(when))
    check("vm: the pass list itself is not taken over", "the pass list itself" in "\n".join(not_taken), str(not_taken))

    def passes():
        torch = pc_harness.select_tree(tree)
        import torch._rust_inductor

        p, applied, not_applied, left = pc_settings.vm_passes(taken)
        before = pc_settings.apply("vm", taken, "before")
        after = pc_settings.apply("vm", taken, "after")
        return next(q.at for q in p if type(q).__name__ == "Regions"), applied, not_applied, left, before, after, torch._rust_inductor.MIN_OPS

    (at, applied, not_applied, left, before, after, min_ops), how = one.forked(passes)
    check("vm: configure(regions={'at': 30}) is in the pass list", at == 30 and len(applied) == 1, f"{at} {applied}")
    check("vm: configure() of a name that is no default pass is said", len(left) == 1 and "nonesuch" in left[0], str(left))
    check("vm: MIN_OPS is assigned", min_ops == 3 and any("MIN_OPS" in line for line in before[0]), f"{min_ops} {before}")
    check("vm: a setter that does not exist is said, not called", len(before[1]) == 1 and "_set_no_such_thing_of_the_selftest" in before[1][0], str(before))
    check("vm: the setter behind torch.vm(...) is called behind it", len(after[0]) == 1 and "_set_cfg_region_reads" in after[0][0] and not after[1], str(after))
    path = os.path.join(work, "vm_settings.json")
    with open(path, "w") as f:
        json.dump(taken, f)

    configured, _ = one.forked(lambda: one.State("vm", tree, path, 30).warm)
    default, _ = one.forked(lambda: one.State("vm", tree, None, 30).warm)
    check("vm: the warm-up follows a configured `regions at` (30 + 6), and is 30 without", (configured, default) == (36, 30), f"{configured} {default}")
    return tc, vm


def suite_of(work, names):
    d = os.path.join(work, "suite_" + "_".join(n[:4] for n in names)[:40])
    os.makedirs(d, exist_ok=True)
    for n in names:
        with open(os.path.join(d, n + ".py"), "w") as f:
            f.write(PROGRAMS[n])
    return d


def go(work, tree, side, suite, label, *more):
    out = os.path.join(work, f"{label}.json")
    argv = ["--side", side, "--tree", tree, "--suite", suite, "--out", out, "--jobs", "4", "--quiet", *more]
    r = run.check(run.arguments(argv), say=lambda line: None)
    return r, out


def runs(work, tree, stock):
    print("4. a tiny suite through run.py")
    everything = suite_of(work, list(PROGRAMS))
    for isolation in ("fork", "spawn"):
        r, out = go(work, tree, "eager", everything, f"eager_{isolation}", "--isolation", isolation, "--timeout", "60")
        o = {n: p["outcome"] for n, p in r["programs"].items()} if r else {}
        want = {"ok_global": "right", "ok_state": "right", "ok_raises": "right", "tiny_one_op": "right", "hangs_when_wrapped": "right", "ends_when_wrapped": "right",
                "bad_reference": "undetermined", "no_warm": "undetermined"}
        check(f"[{isolation}] the function as written: right; a failing schedule and one without t.warm(): undetermined", o == want, str(o))
        check(f"[{isolation}] PATH has \"failed\" and \"counts\", and the log is beside it", bool(r) and r["failed"] == 0 and r["counts"] == {"right": 6, "WRONG": 0, "undetermined": 2}
              and json.load(open(out))["failed"] == 0 and os.path.getsize(out[:-5] + ".log") > 0)
        # Each program's fake is the one of its kind (pc_harness.KINDS): what "the same arguments" means for it.
        policy = {"ok_global": "exact", "ok_state": "identity", "ok_raises": "tensors", "tiny_one_op": "exact"}
        r, out = go(work, tree, "memo", everything, f"memo_{isolation}", "--isolation", isolation, "--timeout", "12", "--forms", "exact,identity,tensors")
        p = r["programs"] if r else {}
        o = {n: x["outcome"] for n, x in p.items()}
        want = {"ok_global": "WRONG", "ok_state": "WRONG", "ok_raises": "WRONG", "tiny_one_op": "WRONG", "hangs_when_wrapped": "WRONG", "ends_when_wrapped": "WRONG",
                "bad_reference": "undetermined", "no_warm": "undetermined"}
        check(f"[{isolation}] the fake that ignores the change: WRONG; undetermined stays undetermined", o == want, str(o))
        check(f"[{isolation}] the fake of each program's kind is wrong BEHIND the first change, not in the warm-up",
              bool(p) and all(p[n]["forms"][f]["outcome"] == "WRONG" and p[n]["forms"][f].get("after_change") for n, f in policy.items()),
              str({n: p[n]["forms"][f].get("why") for n, f in policy.items()} if p else ""))
        check(f"[{isolation}] the kinds' fakes are the ones pc_harness.KINDS names", all(pc_harness.KINDS[p[n]["kind"]][0] == f for n, f in policy.items()) if p else False)
        check(f"[{isolation}] a program that hangs is stopped at the timeout: WRONG", bool(p) and "was stopped after 12 s" in p["hangs_when_wrapped"]["why"], p and p["hangs_when_wrapped"]["why"])
        check(f"[{isolation}] a program that ends its process: WRONG, with the status", bool(p) and "ended with status 7" in p["ends_when_wrapped"]["why"], p and p["ends_when_wrapped"]["why"])
        check(f"[{isolation}] \"failed\" counts the WRONG programs", bool(r) and r["failed"] == 6 and r["counts"]["undetermined"] == 2)
    r, _ = go(work, os.path.join(work, "no_tree_here"), "eager", everything, "no_tree", "--timeout", "30")
    check("a tree without torch: the check does not run (no result)", r is None)


def compilers(work, tree, stock, tc_config, vm_config):
    print("5. the two compilers on the tiny suite")
    good = suite_of(work, ["ok_global", "ok_state", "ok_raises"])
    small = suite_of(work, ["tiny_one_op"])
    r, _ = go(work, tree, "tc", good, "tc_good", "--config", stock, "--timeout", "300", "--backend", "both")
    p = r["programs"] if r else {}
    check("tc: right in both forms", bool(p) and all(x["forms"][f]["outcome"] == "right" for x in p.values() for f in ("inductor", "aot_eager")), str({n: x["why"] for n, x in p.items()}))
    check("tc: a frame was compiled, and none fell back, before the first change", bool(p) and all(x["forms"][f]["compiled_before_change"] and not x["flags"] for x in p.values() for f in x["forms"]))
    check("tc: a change the compiled code depends on was seen (a frame compiled again behind it)",
          bool(p) and all(p[n]["forms"][f]["end"]["frames"] > p[n]["forms"][f]["before"]["frames"] for n in ("ok_global", "ok_raises") for f in p[n]["forms"]))
    r, _ = go(work, tree, "vm", good, "vm_good", "--config", stock, "--timeout", "300")
    p = r["programs"] if r else {}
    check("vm: right in both forms", bool(p) and all(x["forms"][f]["outcome"] == "right" for x in p.values() for f in ("regions", "one-op")), str({n: x["why"] for n, x in p.items()}))
    check("vm: a region had run before the first change in both forms", bool(p) and all(x["forms"][f]["compiled_before_change"] and x["forms"][f]["before"]["runs"] >= 1 for x in p.values() for f in x["forms"]))
    check("vm: the one-op form sets the smallest region size to 1, the other leaves 4", bool(p) and all(x["forms"]["one-op"]["before"]["min_ops"] == 1 and x["forms"]["regions"]["before"]["min_ops"] == 4 for x in p.values()))
    r, _ = go(work, tree, "vm", small, "vm_small", "--config", stock, "--timeout", "300")
    p = r["programs"].get("tiny_one_op") if r else None
    check("vm: a function too small for a region is undetermined and flagged, never right",
          bool(p) and p["outcome"] == "undetermined" and r["counts"]["right"] == 0 and r["failed"] == 0 and any("nothing-compiled-before-the-first-change" in f for f in p["flags"]), str(p))
    r, _ = go(work, tree, "tc", small, "tc_small", "--config", stock, "--timeout", "300")
    check("tc: the same function is a frame of its own: right", bool(r) and r["programs"]["tiny_one_op"]["outcome"] == "right")
    r, _ = go(work, tree, "tc", suite_of(work, ["ok_global"]), "tc_configured", "--config", tc_config, "--timeout", "300", "--backend", "aot_eager")
    s = r["settings"] if r else {"applied": [], "not_applied": [], "not_taken": []}
    check("tc: the settings of a configuration are applied and said", len(s["applied"]) == 3 and any("recompile_limit = 16" in line for line in s["applied"]), str(s["applied"]))
    check("tc: what could not be applied and what was not taken over are said", len(s["not_applied"]) == 1 and len(s["not_taken"]) >= 3, str(s))
    check("tc: right with the settings applied", bool(r) and r["programs"]["ok_global"]["outcome"] == "right" and r["forms"] == ["aot_eager"])
    r, _ = go(work, tree, "vm", suite_of(work, ["ok_global"]), "vm_configured", "--config", vm_config, "--timeout", "300")
    s = r["settings"] if r else {"applied": [], "not_applied": [], "not_taken": []}
    check("vm: the settings of a configuration are applied and said", any("regions=" in line for line in s["applied"]) and any("MIN_OPS" in line for line in s["applied"])
          and any("_set_cfg_region_reads" in line for line in s["applied"]), str(s["applied"]))
    check("vm: what could not be applied and what was not taken over are said", any("_set_no_such_thing" in line for line in s["not_applied"])
          and any("nonesuch" in line for line in s["not_taken"]) and any("pass list itself" in line for line in s["not_taken"]), str(s))
    p = r["programs"]["ok_global"] if r else None
    check("vm: the warm-up is 36 calls under `regions at` 30, and a region had run before the first change",
          bool(p) and r["warm"] == 36 and p["outcome"] == "right" and all(x["compiled_before_change"] for x in p["forms"].values()), str(p and p["forms"])[:600])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True)
    p.add_argument("--work")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    tree = os.path.abspath(a.tree)
    if a.work:
        os.makedirs(a.work, exist_ok=True)
    work = tempfile.mkdtemp(prefix="selftest_", dir=a.work)
    stock = os.path.join(work, "stock_config.py")
    with open(stock, "w") as f:
        f.write('"""An empty configuration: nothing of a compiler is set."""\n')
    try:
        # Parts 1 to 3 need torch: in forks, so that this process stays one that run.py's processes can be forked from.
        for part in (lambda: equal(pc_harness.select_tree(tree)), verdicts):
            failed, how = one.forked(lambda part=part, n=len(FAILED): (part(), FAILED[n:])[1])  # what this part added, from its fork
            FAILED.extend(failed if failed is not None else [f"a part of the self-test ended with {how}"])
        tc_config, vm_config = settings(work, tree)
        runs(work, tree, stock)
        if not a.quick:
            compilers(work, tree, stock, tc_config, vm_config)
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    print(f"selftest: {'every check passed' if not FAILED else f'{len(FAILED)} FAILED: ' + '; '.join(FAILED)}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
