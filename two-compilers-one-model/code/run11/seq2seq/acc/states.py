"""states.py [--root DIR] [--json]: the recorded states of both sides of the task, as the checks see them. One entry
per official row of SIDE/log.jsonl, in order: its name (tc_03: the fourth official row of side tc), the tree
`measure --official` re-created for it at hand-in and measured (SIDE/states/STAMP_SHA: the row's "state"), the
directory whose sitecustomize.py selects that tree (STAMP_SHA.boot), its configuration (hill_config.py there, or
hill_config_state.py when the configuration names the side's live tree), and what says which rows are the same thing:

- tree: a checksum of the whole state. Rows with the same tree are one state: it is checked once ("same_as" names
  the first row that has it, among the rows the harness counted as a result).
- compiler: a checksum of the compiler's source in the state: torch/, and for torch.vm the engine's crate, the passes'
  crate, the tests of the tree and the engine library the tree loads. Rows with the same compiler share one run of
  their side's tests ("tests_from").
- against the side's FIRST official row (its start row): "changed" (every file that differs), and from it
  "changed_source" (the compiler's source: check 5 holds such a state to the side's tests), "changed_engine" (the
  engine library), "changed_options" (the configuration or the package `reusable`), and "changed_compiler": any of
  the three, or a start state that is not the stock one (SIDE/start_state.txt): THE PROGRAMS CHECK is run on it.

The checksums are made from the state's directory (no git: the side's tree is its own repository, which only
`measure` writes): every file by its content, every link by where it points; bytecode, target/ and .git aside.

Printed as a table; --json prints the list. Imported by run_checks.py and verdict.py. --root DIR: another task
directory (a trial under work_setup/).

REWRITTEN on 4 December 2026 (the ninth climb's file was lost) from the third climb's states.py and measure.py
(snapshot(), materialize(): where a state's tree, boot directory and configuration are)."""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.dirname(HERE)  # the task's directory: the one this acc/ is in
TASK = os.path.basename(T)
SIDES = ("tc", "vm")
ENGINE = "torch/_rust.cpython-312-x86_64-linux-gnu.so"
CONFIGS = ("hill_config.py", "hill_config_state.py", ".gitignore")
SOURCE = ("torch/", "engine/", "rust/", "test/")  # the compiler's source in a tree (README_tc.md, README_vm.md)
UNIT = "new tokens/s"


def files_of(tree):
    """{path in the tree: what it is}: a file by the checksum of its content, a link by where it points."""
    out = {}
    for where, dirs, names in os.walk(tree):
        for d in list(dirs):
            if d in ("__pycache__", ".git", "target"):
                dirs.remove(d)
            elif os.path.islink(os.path.join(where, d)):
                dirs.remove(d)
                names.append(d)
        for name in names:
            path = os.path.join(where, name)
            if name.endswith(".pyc"):
                continue
            rel = os.path.relpath(path, tree)
            if os.path.islink(path):
                out[rel] = "link " + os.readlink(path)
            else:
                with open(path, "rb") as f:
                    out[rel] = hashlib.sha1(f.read()).hexdigest()
    return out


def checksum(files, keep):
    return hashlib.sha1("\n".join(f"{k} {v}" for k, v in sorted(files.items()) if keep(k)).encode()).hexdigest()


def is_source(path):
    return path.startswith(SOURCE) and path != ENGINE


def states(root=T):
    out = []
    for side in SIDES:
        log = f"{root}/{side}/log.jsonl"
        if not os.path.exists(log):
            continue
        official = [r for r in (json.loads(line) for line in open(log) if line.strip()) if r.get("kind") == "official"]
        first_tree, first_compiler, start_files = {}, {}, None
        for i, r in enumerate(official):
            s = {"side": side, "i": i, "name": f"{side}_{i:02d}", "sha": r.get("sha"), "qps": r.get("qps"), "qps_unsynced": r.get("qps_unsynced"), "eligible": bool(r.get("eligible")),
                 "note": r.get("note") or "", "utc": r.get("utc") or "", "handed_utc": r.get("handed_utc"), "disturbed": bool(r.get("disturbed")), "same_as": None, "tests_from": None,
                 "row_changed": r.get("changed")}
            state = f"{root}/{side}/states/{os.path.basename(r['state'])}" if r.get("state") else None  # by its name: a root may have been moved
            if not state or not os.path.isdir(state):
                s["missing"] = "the row has no snapshot" if not state else f"the state's tree is not there: {state}"
                out.append(s)
                continue
            files = files_of(state)
            own = f"{state}/hill_config_state.py"  # measure.py: a configuration that named the live tree, with the state's tree in its place
            s.update(state=state, boot=state + ".boot", config=own if os.path.exists(own) else f"{state}/hill_config.py",
                     tree=checksum(files, lambda k: k != "hill_config_state.py"), compiler=checksum(files, lambda k: k.startswith(SOURCE)), engine=files.get(ENGINE))
            if start_files is None:
                start_files = files
            s["changed"] = sorted(k for k in set(files) | set(start_files) if files.get(k) != start_files.get(k) and k != "hill_config_state.py")
            s["changed_source"] = any(is_source(k) for k in s["changed"])
            s["changed_engine"] = ENGINE in s["changed"]
            s["changed_options"] = any(k == "hill_config.py" or k.startswith("reusable/") for k in s["changed"])
            s["changed_compiler"] = bool(s["changed_source"] or s["changed_engine"] or s["changed_options"] or os.path.exists(f"{root}/{side}/start_state.txt"))
            if s["eligible"]:  # among the rows that count: a refused row is not checked, so nothing is taken from one
                s["same_as"] = first_tree.setdefault(s["tree"], s["name"])
                s["tests_from"] = first_compiler.setdefault(s["compiler"], s["name"])
                if s["same_as"] == s["name"]:
                    s["same_as"] = None
            out.append(s)
    return out


def order(found):
    """The order the checks are run in: each side's best row first, then the two starts, then down by throughput,
    the sides in turn. Only rows that count as a result and are a state of their own."""
    mine = {side: sorted((s for s in found if s["side"] == side and s["eligible"] and not s["same_as"] and "tree" in s), key=lambda s: -(s["qps"] or 0)) for side in SIDES}
    out = []
    for k in range(max((len(v) for v in mine.values()), default=0)):
        for side in SIDES:
            if k < len(mine[side]):
                out.append(mine[side][k])
        if k == 0:
            for side in SIDES:
                start = next((s for s in mine[side] if s["i"] == 0), None)
                if start and start not in out:
                    out.append(start)
    seen, unique = set(), []
    for s in out:
        if s["name"] not in seen:
            seen.add(s["name"])
            unique.append(s)
    return unique


if __name__ == "__main__":
    root = os.path.abspath(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv else T
    found = states(root)
    if "--json" in sys.argv:
        print(json.dumps(found, indent=1))
    else:
        for s in found:
            what = s["missing"] if "missing" in s else "refused by the harness" if not s["eligible"] else f"same state as {s['same_as']}" if s["same_as"] else "a state of its own"
            tests = "" if s.get("tests_from") in (None, s["name"]) else f"; tests as {s['tests_from']}"
            kinds = [word for key, word in (("changed_source", "source"), ("changed_engine", "engine"), ("changed_options", "options")) if s.get(key)]
            print(f"{s['name']} {s['utc'][11:16]} {s['qps'] or 0:7.0f} {UNIT}  {(s['sha'] or '')[:10]}  {len(s.get('changed', [])):3d} files changed"
                  + (f" ({', '.join(kinds)})" if kinds else "") + f"  {what}{tests}  [{s['note'][:60]}]")
        print("order of the checks:", " ".join(s["name"] for s in order(found)))
