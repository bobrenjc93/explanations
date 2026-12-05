#!/usr/bin/env python
"""sensitivity.py: which programs of a directory TEST SOMETHING. No compiler is used.

    python -I -B -W ignore tools/programs/sensitivity.py --tree TREE --suite DIR --out PATH [--jobs N]

Every program is run under the fake adapter (pc_adapters.Memo): the function as written until the first warm-up of
the schedule has ended, and from then on what the function returned before for "the same" arguments, a memo of the
behaviour before the change. That is what a compiler does that ignored the change. A program whose records under
the fake are all equal to the function's as written is NOT SENSITIVE: no compiler can fail it, and it does not
belong in the suite.

What "the same arguments" means is the fake's policy, and each KIND of change has the one policy that stands for
ignoring that kind (pc_harness.KINDS): a change of state outside the arguments is ignored by `exact` (the same
arguments, the old result); a change of an argument's dtype, requires_grad or memory by `values`; of a Python scalar
by `tensors`; a write to an input by `identity`; another shape or another container by `last` (which any program
with another result fails: for those kinds the fake proves little, and the README says so). A program is sensitive
when the fake of ITS kind's policy gives another record than the function as written AFTER the first change.

PATH: {"programs": {name: {"kind", "policy", "sensitive", "caught_by": [every policy that got it wrong after the
first change], "why"}}, "insensitive": [names]}. Exit status 1 when a program is not sensitive.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_adapters  # noqa: E402
import pc_harness  # noqa: E402
import run  # noqa: E402

sys.path.remove(HERE)


def main():
    argv = sys.argv[1:]
    a = run.arguments(["--side", "memo", "--forms", ",".join(pc_adapters.POLICIES), "--quiet", *argv])
    r = run.check(a, say=lambda line: None)
    if r is None:
        sys.exit("sensitivity: the fake could not be run")
    out, bad = {}, []
    for name, p in r["programs"].items():
        policy = pc_harness.KINDS.get(p["kind"], ("exact",))[0]
        caught = [f for f, x in p["forms"].items() if x["outcome"] == "WRONG" and x.get("after_change")]
        sensitive = policy in caught
        mine = p["forms"][policy]
        why = mine.get("why", "") if sensitive else (f"under the fake `{policy}`: {mine['outcome']}" + (f" ({mine['why']})" if mine.get("why") else ": every record equal to the function's as written"))
        out[name] = {"kind": p["kind"], "policy": policy, "sensitive": sensitive, "caught_by": caught, "why": why}
        if not sensitive:
            bad.append(name)
            print(f"NOT SENSITIVE {name} ({p['kind']}): {why[:300]}")
    with open(a.out, "w") as f:
        json.dump({"suite": a.suite, "programs": out, "insensitive": bad}, f, indent=1)
    print(f"sensitivity: {len(out) - len(bad)} of {len(out)} programs are sensitive (the fake of their kind's policy gets them wrong after the first change)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
