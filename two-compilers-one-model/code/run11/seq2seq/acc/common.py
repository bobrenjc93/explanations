"""common.py: what the checks of task seq2seq share (decode.py, probe.py, after.py): which tree torch is imported
from, the callable built and warmed as /home/dev/local/hill11/seq2seq/bench.py does it, eager's generator on a copy
of the model, the "other weights" of check 3, and the timing helpers.

The model, the prompts, the generator and THE RULE a result is judged by are task_common.py's (the file beside
bench.py), imported, not copied: load(), prompts_of(), generator_for(), reference(), judge(), changed(). What is
marked "bench.py" below is that file's statement or function, copied: bench.py runs as a script (it parses its own
arguments and loads the model when it is imported), so it cannot be imported.

THE ONE DEVELOPMENT SWITCH: with HILL_ACC_DEVICE=cpu in the environment everything runs on the CPU (the model in
float32, as on the GPU). Three things follow from the switch and nothing else: where the model and the tensors are
(task_common.DEVICE), sync() does nothing, and idle_context() starts no helper process (it returns a record that
says so). Without the variable the scripts are the GPU form."""
import copy, json, os, sys, time

H = "/home/dev/local/hill11"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the task's directory: task_common.py, stock.py
import task_common as task
from task_common import ALSO_STOP, BATCH, EOS, GROUPS, NEEDED, NEW, PAD, POOL, TIE, changed, generator_for, judge, load_config, prompts_of, reference

WARM_CALLS, WARM_S, WARM_CAP = 64, 20.0, 120.0  # bench.py: the warm-up (calls, seconds, the cap for one that does not become steady)
MIN_MOVED = 4  # bench.py: on how many of a batch's sequences a change has to move eager's own answer to say anything
SPEED_FLOOR = 0.9  # TASK.md, check 4: every later speed against the first
PERTURB_SEED, PERTURB_SCALE = 20261204, 0.1  # the "other weights" of check 3 (perturb()): eager's answer moves on 334 of the 384 sequences (7 of them then have a near-tie)

_device = os.environ.get("HILL_ACC_DEVICE") or "cuda"
if _device not in ("cuda", "cpu"):
    sys.exit(f"common.py: HILL_ACC_DEVICE is `cpu` (the development switch) or not set; it is `{_device}`")
DEVICE = task.DEVICE = _device
torch = None  # the module, once use_tree() has imported it


def use_tree(tree):
    """torch from TREE (a side's tree, or a recorded state's: a directory with torch/ in it), as a side's
    boot/sitecustomize.py selects it: the build's finder out of sys.meta_path, the tree first on sys.path (so the
    tree's `reusable` package is found too). The scripts run under `python -I`: nothing else selects a tree."""
    global torch
    tree = os.path.abspath(tree)
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
    sys.path.insert(0, tree)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch as module

    if not os.path.abspath(module.__file__).startswith(tree + os.sep):
        raise AssertionError(f"torch came from {module.__file__}, not from {tree}")
    torch = module
    task.use_torch()
    return torch


def arguments(doc, more=(), values=()):
    """--tree TREE --config FILE --out JSON [--label NAME], as check.py and run_checks.py call every script; MORE:
    (flag, help) pairs of a script's own switches; VALUES: the same for its own options that take a value."""
    import argparse

    parser = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    parser.add_argument("--tree", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="")
    for flag, text in more:
        parser.add_argument(flag, action="store_true", help=text)
    for flag, text in values:
        parser.add_argument(flag, help=text)
    args = parser.parse_args()
    if not args.out.endswith(".json"):
        parser.error("--out names a .json file")
    args.tree, args.config, args.out = (os.path.abspath(v) for v in (args.tree, args.config, args.out))
    return args


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load(perturbed=False):
    """task_common.load(): (model, groups, stop, pad). PERTURBED: the model with other weights (check 3)."""
    model, groups, stop, pad = task.load()
    if perturbed:
        perturb(model)
    return model, groups, stop, pad


def perturb(model, seed=PERTURB_SEED, scale=PERTURB_SCALE):
    """Other weights for the same model (check 3): every parameter times (1 + SCALE * noise), the noise drawn on
    the CPU from SEED (the same values on every device), in place, before anything is compiled."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():  # a tied parameter (the embedding is the encoder's, the decoder's and the head's) comes once
            noise = torch.randn(p.shape, generator=generator, dtype=torch.float32)
            p.mul_((1.0 + scale * noise).to(device=p.device, dtype=p.dtype))


def judge_all(verdicts):
    """The rule for several batches judged together (a setting of check 1: all its sequences): every sequence
    right, and at least NEEDED of ALL of them eager's whole. (judge() alone asks it of a batch's 16, of which 95%
    is every one: a batch in which eager has one near-tie would then have to be eager's behind the near-tie too.)"""
    sequences, right, whole, near = (sum(v[k] for v in verdicts) for k in ("sequences", "right", "whole", "with_a_near_tie"))
    out = {"ok": bool(right == sequences and whole >= NEEDED * sequences), "sequences": sequences, "right": right, "whole": whole, "with_a_near_tie": near,
           "batches_judged": len(verdicts), "batches_ok_alone": sum(bool(v["ok"]) for v in verdicts)}
    why = sorted({v["why"] for v in verdicts if "why" in v})
    return dict(out, why=why) if why else out


def probe_ok(entry):
    """check.py's own rule for one probe: it did not raise, and what it has of followed / right / right_after_undo is true."""
    return "raised" not in entry and all(entry[k] for k in ("followed", "right", "right_after_undo") if k in entry)


PROBES = (  # check 2: the names of probe.py's entries, in the order they are made (verdict.py holds a state to every one)
    "a weight of the decoder updated in place",
    "a weight of the encoder updated in place",
    "the embedding of one token updated in place",
    "a weight written through .data",
    "a parameter replaced by a new one",
    "a normalization's epsilon edited",
    "the generator's max_new_tokens edited",
    "the generator's stop_ids replaced by another tensor, and its pad_id edited",
    "the generator's stop_ids edited in place",
    "model.train() with the dropouts edited, and model.eval()",
    "a batch of 3 prompts",
    "a batch of one prompt",
    "prompts cut to 12 tokens",
    "prompts of two sentences",
    "a result kept as tensors across later calls",
    "a result kept through DLPack across later calls",
    "the caller overwrites a result",
    "the timed shape again",
)


def steady(times, half):  # bench.py
    a, b = sum(times[-2 * half:-half]), sum(times[-half:])
    return abs(a - b) <= 0.02 * max(a, b)


def throttled_s():  # bench.py
    """CPU-seconds the container has been throttled for so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def warm_up(fn, pool):
    """bench.py's warm-up: at least 64 calls (four times round the sixteen batches) and 20 s, then until the last
    16 calls take what the 16 before them took (or 120 s)."""
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        fn(*pool[len(times) % POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= WARM_CALLS and elapsed >= WARM_S and (steady(times, 16) or elapsed > WARM_CAP):
            break
    return {"warmup_calls": len(times), "warmup_s": elapsed, "warmup_steady": steady(times, 16)}


def settle(fn, pool, cap_s=30.0):
    """bench.py's settling before a take: at least once round the batches and 3 s, then until the last 16 calls
    take what the 16 before them took (or CAP_S)."""
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        fn(*pool[len(times) % POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= POOL and elapsed >= 3 and (len(times) >= 2 * POOL and steady(times, 16) or elapsed > cap_s):
            break
    return {"settle_calls": len(times), "settle_s": elapsed, "settled": steady(times, 16) if len(times) >= 2 * POOL else None}  # None: the cap came before two rounds (bench.py)


def idle_context():
    """One idle CUDA context, made and released (tools/idle_context.py says what it is for): its record. Under the
    development switch there is no device to make one on: a record that says so, and no helper process."""
    if DEVICE == "cpu":
        return {"ok": False, "skipped": "HILL_ACC_DEVICE=cpu: no device, no context"}
    module = {"__name__": "idle_context", "__file__": f"{H}/tools/idle_context.py"}
    exec(compile(open(module["__file__"]).read(), module["__file__"], "exec"), module)  # (read, not imported: no bytecode is left beside it)
    return module["make"]()


def start(args, perturbed=False):
    """What decode.py, probe.py and after.py begin with, in bench.py's order: the tree's torch is there already
    (use_tree()); the model and the prompts; eager's generator over a copy of the model made before anything of the
    side under test is loaded; the ORIGINAL generator; build(model, example_inputs, generator); the first call;
    the warm-up round the sixteen timed batches. Returns (model, groups, pool, generator, fn, eager, result so
    far); eager.model is eager's copy. Call it under torch.no_grad()."""
    began = time.perf_counter()
    model, groups, stop, pad = load(perturbed)
    pool = [prompts_of(g) for g in groups[:POOL]]
    eager = generator_for(copy.deepcopy(model), stop, pad)
    result = {"label": args.label, "tree": args.tree, "config": args.config, "torch": os.path.dirname(torch.__file__), "device": DEVICE,
              "info": {"model_s": time.perf_counter() - began}}
    if DEVICE == "cpu":
        result["development_switch"] = "HILL_ACC_DEVICE=cpu: on the CPU; no synchronization, no idle context; not a result of the GPU form"
    generator = generator_for(model, stop, pad)
    config = load_config(args.config)
    t = time.perf_counter()
    fn = config.build(model, pool[0], generator)
    fn(*pool[0])
    sync()
    result["info"]["first_call_s"] = time.perf_counter() - t
    result["info"].update(warm_up(fn, pool))
    return model, groups, pool, generator, fn, eager, result


def write(result, out):
    """The output file (whole, or not there) and the same on the terminal."""
    with open(out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".tmp", out)
    print(json.dumps(result, indent=1))
