#!/usr/bin/env python
"""bar.py: THE BAR FOR INCLUSION, applied to a directory of candidate programs on UNCHANGED compilers.

    python -I -B -W ignore tools/programs/bar.py --tree TREE --suite DIR --out PATH [--runs 3] [--jobs N]
                                                 [--isolations fork,fork,spawn]

TREE is an untouched tree (stock torch.compile, the unchanged engine); no configuration is read. A program is in the
suite only if, in EVERY one of the runs (each program in a process of its own every time):
  1. the function as written, run twice in two processes, makes the same records (`eager`), and its records are the
     same in every run and under every adapter (the reference's digest): the program is deterministic;
  2. it is SENSITIVE: the fake of its kind's policy gets it wrong after the first change (sensitivity.py);
  3. stock torch.compile gets it right in both forms (torch.compile(fn) at its defaults, and backend aot_eager), with
     a frame compiled and no frame fallen back when the first change is made;
  4. the unchanged engine gets it right: no form WRONG, and right with a region that had run when the first change
     was made in at least one of the two forms (regions as the engine makes them; smallest region one operator).
PATH: {"programs": {name: {"kind", "passes", "reasons": [...], "excluded": the line for EXCLUDED.txt when a compiler
got it wrong, "sensitive", "caught_by", "outcomes": {adapter form: [per run]}, "compiled_before": {form: [per run]},
"vm_change_seen": ...}}, "passing": [...], "failing": [...]}. Exit status 1 when a program does not pass.
"""
import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_adapters  # noqa: E402
import pc_harness  # noqa: E402
import run  # noqa: E402

sys.path.remove(HERE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--isolations", default="fork", help="the isolation of each run, with commas (the last one is repeated)")
    p.add_argument("--jobs", type=int, default=min(len(os.sched_getaffinity(0)), 8))
    p.add_argument("--only")
    p.add_argument("--timeout", default="180")
    a = p.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    stock = tempfile.NamedTemporaryFile("w", suffix=".py", prefix="stock_config_", dir=out_dir, delete=False)
    stock.write('"""An empty configuration: nothing of a compiler is set."""\n')
    stock.close()
    isolations = a.isolations.split(",")
    sides = (("eager", None), ("memo", ",".join(pc_adapters.POLICIES)), ("tc", None), ("vm", None))
    rows = {}
    try:
        for i in range(a.runs):
            isolation = isolations[min(i, len(isolations) - 1)]
            for side, forms in sides:
                argv = ["--side", side, "--tree", a.tree, "--suite", a.suite, "--out", f"{a.out[:-5]}.run{i + 1}.{side}.json", "--jobs", str(a.jobs),
                        "--isolation", isolation, "--timeout", a.timeout, "--quiet"]
                argv += ["--forms", forms] if forms else []
                argv += ["--config", stock.name] if side in ("tc", "vm") else []
                argv += ["--only", a.only] if a.only else []
                r = run.check(run.arguments(argv), say=lambda line: None)
                if r is None:
                    sys.exit(f"bar: run {i + 1}, side {side}: could not run")
                print(f"run {i + 1} ({isolation}) {side}: {r['counts']} in {r['seconds']:.0f} s", flush=True)
                for name, prog in r["programs"].items():
                    row = rows.setdefault(name, {"kind": prog["kind"], "outcomes": {}, "why": {}, "compiled_before": {}, "digests": set(), "flags": set(), "seen": {}})
                    for form, x in prog["forms"].items():
                        key = f"{side} {form}"
                        row["outcomes"].setdefault(key, []).append(x["outcome"])
                        if x.get("why"):
                            row["why"].setdefault(key, x["why"])
                        row["compiled_before"].setdefault(key, []).append(bool(x.get("compiled_before_change")))
                        if x.get("reference_digest"):
                            row["digests"].add(x["reference_digest"])
                        row["flags"].update(f"{key}: {f}" for f in x.get("flags", []))
                        if side == "vm" and x.get("before") and x.get("end"):
                            b, e = x["before"], x["end"]
                            row["seen"][form] = e.get("variants", 0) > b.get("variants", 0) or e.get("misses", 0) > b.get("misses", 0) or e.get("regions", 0) != b.get("regions", 0)
                        if side == "tc" and x.get("before") and x.get("end"):
                            row["seen"][form] = x["end"].get("frames", 0) > x["before"].get("frames", 0)
                        if side == "memo":
                            row.setdefault("caught", {}).setdefault(form, []).append(x["outcome"] == "WRONG" and bool(x.get("after_change")))
    finally:
        os.unlink(stock.name)
    passing, failing = [], []
    for name, row in sorted(rows.items()):
        reasons, excluded = [], []
        o = row["outcomes"]
        policy = pc_harness.KINDS.get(row["kind"], ("exact",))[0]
        if any(x != "right" for x in o["eager as-written"]):
            reasons.append(f"the function as written against itself: {o['eager as-written']} ({row['why'].get('eager as-written', '')[:200]})")
        if len(row["digests"]) != 1:
            reasons.append(f"not deterministic: {len(row['digests'])} different lists of records as written")
        row["sensitive"] = all(row["caught"][policy])
        row["caught_by"] = sorted(k for k, v in row["caught"].items() if all(v))
        if not row["sensitive"]:
            reasons.append(f"not sensitive: the fake `{policy}` is not wrong after the first change ({o['memo ' + policy]}; {row['why'].get('memo ' + policy, 'every record equal')[:160]})")
        for key in ("tc inductor", "tc aot_eager"):
            if any(x != "right" for x in o[key]):
                reasons.append(f"{key}: {o[key]}: {row['why'].get(key, '')[:300]}")
                if "WRONG" in o[key]:
                    excluded.append(f"torch.compile [{key.split()[1]}]: {row['why'].get(key, '')[:300]}")
            if any("fell-back" in f and f.startswith(key) for f in row["flags"]):
                reasons.append(f"{key}: a frame fell back before the first change")
        vm = ("vm regions", "vm one-op")
        for key in vm:
            if "WRONG" in o[key]:
                reasons.append(f"{key}: {o[key]}: {row['why'].get(key, '')[:300]}")
                excluded.append(f"torch.vm [{key.split()[1]}]: {row['why'].get(key, '')[:300]}")
        if not any(all(x == "right" for x in o[key]) for key in vm) and not any("WRONG" in o[key] for key in vm):
            reasons.append("vm: in neither form a region had run when the first change was made: " + "; ".join(f"{key} {o[key]}" for key in vm))
        for key, runs in o.items():
            if len(set(runs)) != 1:
                reasons.append(f"{key}: not the same outcome in every run: {runs}")
        row.update(passes=not reasons, reasons=reasons, excluded="; ".join(excluded), digests=sorted(row["digests"]), flags=sorted(row["flags"]))
        (failing if reasons else passing).append(name)
        if reasons:
            print(f"FAILS {name} ({row['kind']}):")
            for r in reasons:
                print(f"    {r}")
    with open(a.out, "w") as f:
        json.dump({"suite": os.path.abspath(a.suite), "tree": os.path.abspath(a.tree), "runs": a.runs, "isolations": isolations, "programs": rows, "passing": passing, "failing": failing}, f, indent=1)
    held = {key: sum(1 for r in rows.values() if all(r["compiled_before"].get(key, [False]))) for key in ("tc inductor", "tc aot_eager", "vm regions", "vm one-op")}
    print(f"bar: {len(passing)} of {len(rows)} programs pass; compiled code held and run before the first change in every run: {held}")
    sys.exit(1 if failing else 0)


if __name__ == "__main__":
    main()
