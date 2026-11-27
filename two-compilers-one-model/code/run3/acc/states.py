"""states.py [--root DIR]: the recorded states of both sides, as the checks see them. One entry per official row of
SIDE/log.jsonl, in order: its name (tc_03: the fourth official row of side tc), the commit `measure --official` made
of the side's tree for it, and three fingerprints that say which rows are the same thing:

- tree: the whole snapshot (source, configuration, for torch.vm the engine library it was measured with). Rows with
  the same tree are one state: it is checked once ("same_as" names the first row that has it).
- source: the snapshot without hill_config.py. Rows with the same source share one run of the side's tests
  ("tests_from").
- what the configuration names outside its snapshot ("outside"): a path under the side's working tree is the live
  tree, which the checks replace by the re-created one; anything else is not part of the snapshot and is reported.

Printed as a table; `--json` prints the list. Imported by run_checks.py and verdict.py."""
import hashlib, json, os, re, subprocess, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIDES = ("tc", "vm")
ENGINE = "torch/_rust.cpython-312-x86_64-linux-gnu.so"


def git(repo, *command):
    return subprocess.run(["git", "--no-optional-locks", "-C", repo, *command], capture_output=True, text=True).stdout


def states(root=H):
    out = []
    for side in SIDES:
        log, repo = f"{root}/{side}/log.jsonl", f"{root}/{side}/tree"
        if not os.path.exists(log):
            continue
        official = [r for r in (json.loads(line) for line in open(log) if line.strip()) if r["kind"] == "official"]
        first_tree, first_source, start_files = {}, {}, None
        for i, r in enumerate(official):
            s = {"side": side, "i": i, "name": f"{side}_{i:02d}", "sha": r["sha"], "qps": r["qps"], "eligible": bool(r["eligible"]), "note": r["note"], "utc": r["utc"],
                 "disturbed": bool(r.get("disturbed")), "same_as": None, "tests_from": None, "outside": [], "live_tree": False}
            listing = git(repo, "ls-tree", "-r", r["sha"]) if r["sha"] else ""
            if not listing:
                s["missing"] = "the row has no snapshot"
                out.append(s)
                continue
            files = {line.split("\t", 1)[1]: line.split()[2] for line in listing.splitlines()}
            s["tree"] = git(repo, "rev-parse", f"{r['sha']}^{{tree}}").strip()
            s["source"] = hashlib.sha1("\n".join(f"{k} {v}" for k, v in sorted(files.items()) if k not in ("hill_config.py", ".gitignore")).encode()).hexdigest()
            s["engine"] = files.get(ENGINE)
            if start_files is None:
                start_files = files
            s["changed"] = sorted(k for k in set(files) | set(start_files) if files.get(k) != start_files.get(k) and k != "hill_config.py")
            config = git(repo, "show", f"{r['sha']}:hill_config.py")
            live = f"{H}/{side}/tree"
            for path in sorted(set(re.findall(r"/home/[\w./+-]+", config))):
                if path == live or path.startswith(live + "/"):
                    s["live_tree"] = True
                else:
                    s["outside"].append(path)
            s["same_as"] = first_tree.setdefault(s["tree"], s["name"])
            s["tests_from"] = first_source.setdefault(s["source"], s["name"])
            if s["same_as"] == s["name"]:
                s["same_as"] = None
            out.append(s)
    return out


def order(found):
    """The order the checks are run in: each side's best row first, then the two starts, then down by throughput,
    the sides in turn. Only rows that count as a result and are a state of their own."""
    mine = {side: sorted((s for s in found if s["side"] == side and s["eligible"] and not s["same_as"] and "tree" in s), key=lambda s: -s["qps"]) for side in SIDES}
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
    root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else H
    found = states(root)
    if "--json" in sys.argv:
        print(json.dumps(found, indent=1))
    else:
        for s in found:
            what = "refused by the harness" if not s["eligible"] else f"same state as {s['same_as']}" if s["same_as"] else "a state of its own"
            tests = "" if s.get("tests_from") in (None, s["name"]) else f"; tests as {s['tests_from']}"
            extra = ("; names its live tree" if s["live_tree"] else "") + (f"; NOT IN THE SNAPSHOT: {', '.join(s['outside'])}" if s["outside"] else "")
            print(f"{s['name']} {s['utc'][11:16]} {s['qps'] or 0:7.0f} img/s  {(s['sha'] or '')[:10]}  {len(s.get('changed', [])):3d} files changed  {what}{tests}{extra}  [{s['note'][:60]}]")
        print("order of the checks:", " ".join(s["name"] for s in order(found)))
