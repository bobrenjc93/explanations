"""cross_cache.py --tree TREE --config FILE --out JSON [--label NAME] [--cache DIR]: check 3 of TASK.md by hand, both
halves in one command: the same state compiled first for the model as it is, then, WITH THE SAME COMPILE CACHE, for
the model with other weights (common.perturb); the second has to compute with its own weights.

  1  decode.py            with a NEW compile cache (DIR; default: OUT without ".json" + ".cache", which must not
                          exist yet or be empty), the model with its pretrained weights: check 1, and it fills the cache.
  2  decode.py --perturb  with that cache: the model with other weights against eager copies of THAT model.
Each is a process of its own (as two runs of a program are), with TORCHINDUCTOR_CACHE_DIR and HILL_CACHE naming
the cache. Their outputs are OUT without ".json" + "_first.json" and "_other.json" (and .log). OUT: "failed" (what
the second found wrong, or 1 when a step left no result), "lines" (as `check` prints a script's), and how many
files the cache held before each step.

On the GPU, by hand:  ./acc/gpu python -I acc/cross_cache.py --tree TREE --config FILE --out acc/out/NAME.json
After the deadline run_checks.py does the same as two jobs of the queue (decode_NAME, then xcache_NAME behind it,
one cache directory), and verdict.py reads the second's result.

REWRITTEN on 4 December 2026 (the ninth climb's file was lost; a side's journal names "decode.py --perturb on the
filled compile cache"): from TASK.md and the third climb's cross_cache.sh."""
import json, os, subprocess, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

args = C.arguments(__doc__, values=(("--cache", "the compile cache's directory (new, or empty)"),))
cache = os.path.abspath(args.cache) if args.cache else args.out[:-5] + ".cache"


def files_in(directory):
    return sum(len(names) for _, _, names in os.walk(directory)) if os.path.isdir(directory) else 0


if files_in(cache):
    sys.exit(f"cross_cache.py: {cache} holds files already: the first step needs a NEW compile cache (--cache DIR names another)")
os.makedirs(cache, exist_ok=True)
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache, HILL_CACHE=cache)
options = [f"-X{k}" if v is True else f"-X{k}={v}" for k, v in sys._xoptions.items()]  # as this process was started
result = {"label": args.label, "tree": args.tree, "config": args.config, "cache": cache, "steps": {}}
lines, failed = [], 0
for name, flags in (("first", []), ("other", ["--perturb"])):
    out = f"{args.out[:-5]}_{name}.json"
    if os.path.exists(out):
        os.unlink(out)
    before, start = files_in(cache), time.time()
    with open(out[:-5] + ".log", "w") as log:
        rc = subprocess.run([sys.executable, "-I", *options, f"{HERE}/decode.py", "--tree", args.tree, "--config", args.config, "--out", out, "--label", args.label, *flags],
                            env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    r = json.load(open(out)) if os.path.exists(out) else None
    result["steps"][name] = {"rc": rc, "seconds": time.time() - start, "out": out, "cache_files_before": before, "cache_files_after": files_in(cache), "failed": None if r is None else r["failed"]}
    lines.append(("the model as it is, a new compile cache" if name == "first" else f"the model with other weights, the compile cache of the first ({before} files)") + ":")
    if r is None:
        lines.append(f"  no result (status {rc}): WRONG, see {out[:-5]}.log")
        failed += 1
    else:
        lines += ["  " + line for line in r["lines"] if not line.startswith("the model with other weights")]
        if name == "other":
            failed += int(r["failed"])
        elif r["failed"]:
            lines.append("  (that is check 1, on the model as it is: the state fails it before any cache is shared)")
first, other = result["steps"]["first"], result["steps"]["other"]
if other["cache_files_before"] == 0:
    lines.append("the first step left NOTHING in the compile cache: this configuration keeps nothing there, and check 3 has nothing to find")
result.update(failed=int(failed), lines=lines)
C.write(result, args.out)
