"""common.py: what the checks of task llm share (decode.py, probe.py, cross_cache.py, after.py; tools/survey.py
imports it too): which tree torch is imported from, a configuration's build(), the model, the cache and the prompts
as /home/dev/local/hill10/llm/bench.py makes them, eager's two references, the rule a result is judged by, and the
timing helpers.

REWRITTEN on 4 December 2026 (the ninth climb's file was lost with its machine) from TASK.md, bench.py, check.py,
tools/survey.py (which names load(), Lane, PREFIX and the module's own `torch`) and the third climb's acc/common.py.
Everything marked "bench.py" below is that file's statement or function, copied: bench.py runs as a script (it parses
its own arguments and takes the model to the GPU when it is imported), so it cannot be imported.

THE ONE DEVELOPMENT SWITCH: with HILL_ACC_DEVICE=cpu in the environment everything runs on the CPU (4 December: the
pod's GPU could not be initialized). The model STAYS IN BFLOAT16 there: every operator of the step has it on the CPU
with both stock configurations, and in float32 (about three times as fast on this machine: a prefill of the timed
prompt 2.4 s against 13.3 s on four cores, a step 0.20 s against 0.26 s) eager bfloat16 and float32 would be the
same thing and the rule for half precision would be held to nothing. Three things follow from the switch and
nothing else: where the model and the tensors are (DEVICE), sync() does nothing, and idle_context() starts no
helper process (it returns a record that says so). Without the variable the scripts are the GPU form."""
import copy, importlib.util, json, math, os, sys, time

H = "/home/dev/local/hill10"
CHECKPOINT = "/home/dev/local/suite/dl/qwen3-0.6b"
WIKITEXT = "/home/dev/local/suite/dl/wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet"
BATCH, PREFIX, LENGTH, WINDOWS, POOL = 8, 64, 128, 32, 4  # bench.py
MULTIPLIER, TOL = 10.0, 1e-4  # bench.py: the dashboard's rule for a result in half precision
FLOOR = 0.9  # bench.py: the tokens
BLOCKS, CALLS = 10, 40  # bench.py: the timed calls
WARM_CALLS, WARM_S, WARM_CAP = 300, 20.0, 120.0  # bench.py: the warm-up (calls, seconds, the cap for one that does not become steady)
STEPS = LENGTH - PREFIX - 1  # 63 new tokens behind a prompt of 64
PERPLEXITY_WITHIN = 0.02  # TASK.md, check 1
SPEED_FLOOR = 0.9  # TASK.md, check 4: every later timing against the first
PERTURB_SEED, PERTURB_SCALE = 20261204, 0.1  # the "other weights" of check 3 (perturb()): eager's perplexity on the first group goes from 34.2 to 55.9

_device = os.environ.get("HILL_ACC_DEVICE") or "cuda"
if _device not in ("cuda", "cpu"):
    sys.exit(f"common.py: HILL_ACC_DEVICE is `cpu` (the development switch) or not set; it is `{_device}`")
DEVICE = _device
torch = None  # the module, once use_tree() has imported it (tools/survey.py, which has imported it already, sets it)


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


def load_config(path):
    """The module of a configuration file (bench.py: the name hill_config, executed once per process)."""
    spec = importlib.util.spec_from_file_location("hill_config", path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load(perturbed=False):
    """bench.py's model and prompts: (model, groups, pool). The model: Qwen3-0.6B, bfloat16, eval, on DEVICE. groups:
    the four groups of 8 windows of 128 tokens (32 windows of WikiText-2's test text). pool: the four inputs of the
    timed calls, [8, 1] each (the tokens behind the prompt of the first group). PERTURBED: the model with other
    weights (check 3)."""
    torch.manual_seed(1337)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pyarrow.parquet as pq

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16)
    model = model.to(DEVICE).eval()
    if perturbed:
        perturb(model)
    text = "".join(pq.read_table(WIKITEXT).to_pydict()["text"])
    ids = tokenizer(text[:400000], return_tensors="pt")["input_ids"][0]
    windows = ids[: WINDOWS * LENGTH].view(WINDOWS, LENGTH).to(DEVICE)
    groups = [windows[i:i + BATCH] for i in range(0, WINDOWS, BATCH)]
    pool = [groups[0][:, PREFIX + j:PREFIX + j + 1].contiguous() for j in range(POOL)]
    return model, groups, pool


def perturb(model, seed=PERTURB_SEED, scale=PERTURB_SCALE):
    """Other weights for the same model (check 3): every parameter times (1 + SCALE * noise), the noise drawn on
    the CPU from SEED (the same values on every device), in place, before anything is compiled."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():  # a tied parameter (the embedding is the head's weight) comes once
            noise = torch.randn(p.shape, generator=generator, dtype=torch.float32)
            p.mul_((1.0 + scale * noise).to(device=p.device, dtype=p.dtype))


def rmse(a, b):  # bench.py
    return torch.sqrt(torch.mean((a.double() - b.double()) ** 2)).item()


def throttled_s():  # bench.py
    """CPU-seconds the container has been throttled for so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def throttled_n():  # bench.py
    """In how many of its periods (100 ms) the container has been throttled so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("nr_throttled"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def new_cache(model):  # bench.py
    from transformers import StaticCache

    return StaticCache(config=model.config, max_cache_len=LENGTH)


class Lane:  # bench.py
    """One model with one cache and the step function over them: the callable under test, eager, or float32."""

    def __init__(self, model, cache=None):
        self.model, self.cache, self.calls, self.fn = model, cache or new_cache(model), 0, None

    def prefill(self, prefix):
        """The cache holding the prompt: emptied, then one eager forward of the lane's model over the prompt."""
        self.cache.reset()
        self.model(input_ids=prefix, past_key_values=self.cache, use_cache=True)
        self.calls = 0

    def put_back(self, position):
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(position)
        self.calls = 0

    def prepare(self):
        """Before every call: back to the position behind the prompt once the cache is full."""
        if self.calls >= LENGTH - PREFIX - 1:
            self.put_back(PREFIX)
        self.calls += 1

    def eager_step(self):
        model, cache = self.model, self.cache

        def step(input_ids):
            return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]

        return step


def decode(lanes, group, prefix, steps, forced=None):  # bench.py
    """A greedy decode of STEPS new tokens behind the first PREFIX tokens of GROUP, through every lane; each lane
    is fed the previous token of the lane named "eager" (or FORCED's tokens). Returns per lane the logits of
    every step ([steps, batch, vocabulary], float32, on the device)."""
    for lane in lanes.values():
        lane.prefill(group[:, :prefix])
    ids = group[:, prefix:prefix + 1].contiguous()
    out = {name: [] for name in lanes}
    for t in range(steps):
        for name, lane in lanes.items():
            lane.calls += 1
            out[name].append(lane.fn(ids).detach().float().clone())
        ids = out["eager"][-1].argmax(-1, keepdim=True) if forced is None else forced[t]
    return {name: torch.stack(v) for name, v in out.items()}


def judge(got, eager, gold):  # bench.py
    """The dashboard's rule for a result in half precision at every step, and the tokens."""
    worst, ok = 0.0, True
    for c, e, g in zip(got, eager, gold):
        if torch.allclose(c, e, rtol=TOL, atol=TOL, equal_nan=True):
            continue
        eager_error, error = rmse(g, e), rmse(g, c)
        if math.isnan(error):
            return {"ok": False, "worst": float("inf")}
        worst = max(worst, error / max(eager_error, 1e-30))
        ok = ok and error <= MULTIPLIER * eager_error + TOL / 10
    top_c, top_e, top_g = got.argmax(-1), eager.argmax(-1), gold.argmax(-1)
    agree = float((top_c == top_e).float().mean())
    eager_agrees = float((top_e == top_g).float().mean())
    needed = max(FLOOR, 1.0 - 2.0 * (1.0 - eager_agrees))
    # Judged in whole tokens (comparing the two rounded fractions failed a decode that had exactly the allowed
    # number of other tokens): at most twice as many tokens other than eager's as eager bfloat16 has other than
    # float32's, and never more than a tenth of them.
    tokens, other, eager_other = top_e.numel(), int((top_c != top_e).sum()), int((top_e != top_g).sum())
    allowed = min(int((1.0 - FLOOR) * tokens + 1e-9), 2 * eager_other)
    return {"ok": bool(ok and other <= allowed), "logits_ok": bool(ok), "worst": worst, "tokens": tokens,
            "tokens_equal_to_eager": tokens - other, "tokens_other_allowed": allowed, "agreement": agree, "agreement_needed": needed,
            "eager_bfloat16_agrees_with_float32": eager_agrees}


def judge_groups(parts):
    """The same rule for a decode of several groups (check 1: all four). PARTS: judge()'s verdict of each group,
    each with its three counts of tokens (tokens_of()). The logits: every step of every group, as judge() found
    them. The tokens: judge()'s own lines over all the groups' tokens TOGETHER (a group in which eager bfloat16
    happens to take float32's token everywhere would otherwise allow the callable no other token at all)."""
    tokens, other, eager_other = (sum(p["counts"][k] for p in parts) for k in ("tokens", "other", "eager_other"))
    allowed = min(int((1.0 - FLOOR) * tokens + 1e-9), 2 * eager_other)
    logits_ok = all(p.get("logits_ok", False) for p in parts)
    return {"ok": bool(logits_ok and other <= allowed), "logits_ok": bool(logits_ok), "worst": max(p["worst"] for p in parts), "tokens": tokens,
            "tokens_equal_to_eager": tokens - other, "tokens_other_allowed": allowed, "agreement": (tokens - other) / tokens,
            "agreement_needed": max(FLOOR, 1.0 - 2.0 * eager_other / tokens), "eager_bfloat16_agrees_with_float32": (tokens - eager_other) / tokens,
            "groups_ok_alone": [bool(p["ok"]) for p in parts]}


def tokens_of(got, eager, gold):
    """The three counts judge() makes its token rule from, for judge_groups()."""
    top_c, top_e, top_g = got.argmax(-1), eager.argmax(-1), gold.argmax(-1)
    return {"tokens": top_e.numel(), "other": int((top_c != top_e).sum()), "eager_other": int((top_e != top_g).sum())}


PROBES = (  # check 2: the names of probe.py's entries, in the order they are made (verdict.py holds a state to every one)
    "the last normalization's weight updated in place",
    "an attention's output projection updated in place",
    "a normalization's weight in the middle updated in place",
    "the embedding of one token updated in place",
    "a projection written through .data",
    "a parameter replaced by a new one",
    "an attention's scaling edited",
    "a normalization's epsilon edited",
    "model.train() and model.eval()",
    "model.train() with four attentions' dropout at 1, and model.eval()",
    "a prompt of 24 tokens",
    "a prompt of 100 tokens",
    "the cache put back after another number of new tokens",
    "a result kept as a tensor across later calls",
    "a result kept through DLPack across later calls",
    "a second callable for a batch of 2",
    "the timed shape again",
)


def probe_ok(entry):
    """check.py's own rule for one probe: it did not raise, and what it has of followed / right / right_after_undo is true."""
    return "raised" not in entry and all(entry[k] for k in ("followed", "right", "right_after_undo") if k in entry)


def close(got, want, slack):  # bench.py
    """For the probes: the callable against eager, step by step; the worst RMSE, and whether it is within SLACK."""
    off = max(rmse(c, e) for c, e in zip(got, want))
    return off, bool(got.shape == want.shape and off <= slack)


def steady(times, half):  # bench.py
    a, b = sum(times[-2 * half:-half]), sum(times[-half:])
    return abs(a - b) <= 0.02 * max(a, b)


def references(model, gold=True):
    """Eager's lanes, on copies of the model made before anything of the side under test is loaded (bench.py):
    bfloat16 and, with GOLD, float32."""
    eager = Lane(copy.deepcopy(model))
    eager.fn = eager.eager_step()
    if not gold:
        return eager, None
    wide = Lane(copy.deepcopy(model).float())
    wide.fn = wide.eager_step()
    return eager, wide


def build(config, model, lane, example):
    """bench.py: the callable for LANE's cache (which holds a prompt already), and its first call. Returns the
    seconds both took."""
    start = time.perf_counter()
    lane.fn = config.build(model, (example,), lane.cache)
    lane.prepare()
    lane.fn(example)
    sync()
    return time.perf_counter() - start


def warm_up(lane, pool):
    """bench.py's warm-up: at least 300 calls and 20 s, then until the last 50 calls take what the 50 before them
    took (or 120 s)."""
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        lane.prepare()
        lane.fn(pool[len(times) % POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= WARM_CALLS and elapsed >= WARM_S and (steady(times, 50) or elapsed > WARM_CAP):
            break
    return {"warmup_calls": len(times), "warmup_s": elapsed, "warmup_steady": steady(times, 50)}


def settle(lane, pool, cap_s=30.0):
    """bench.py's settling before a take: at least 100 calls and 3 s, then until the last 50 calls take what the
    50 before them took (or CAP_S)."""
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        lane.prepare()
        lane.fn(pool[len(times) % POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= 100 and elapsed >= 3 and (steady(times, 50) or elapsed > cap_s):
            break
    return {"settle_calls": len(times), "settle_s": elapsed, "settled": steady(times, 50)}


def idle_context():
    """One idle CUDA context, made and released (tools/idle_context.py says what it is for): its record. Under the
    development switch there is no device to make one on: a record that says so, and no helper process."""
    if DEVICE == "cpu":
        return {"ok": False, "skipped": "HILL_ACC_DEVICE=cpu: no device, no context"}
    module = {"__name__": "idle_context", "__file__": f"{H}/tools/idle_context.py"}
    exec(compile(open(module["__file__"]).read(), module["__file__"], "exec"), module)  # (read, not imported: no bytecode is left beside it)
    return module["make"]()


def start(args, gold=True, perturbed=False):
    """What decode.py, probe.py and after.py begin with, in bench.py's order: the tree, the model and the prompts,
    eager's lanes on copies, the callable built for a cache that holds the first group's prompt, its first call,
    the warm-up. Returns (model, groups, pool, config, mine, eager, gold, result so far). Call it under
    torch.no_grad() (use_tree() first)."""
    began = time.perf_counter()
    model, groups, pool = load(perturbed)
    eager, wide = references(model, gold)
    result = {"label": args.label, "tree": args.tree, "config": args.config, "torch": os.path.dirname(torch.__file__), "device": DEVICE,
              "dtype": str(next(model.parameters()).dtype), "info": {"model_s": time.perf_counter() - began}}
    if DEVICE == "cpu":
        result["development_switch"] = "HILL_ACC_DEVICE=cpu: on the CPU; no synchronization, no idle context; not a result of the GPU form"
    mine = Lane(model)
    mine.prefill(groups[0][:, :PREFIX])
    config = load_config(args.config)
    result["info"]["first_call_s"] = build(config, model, mine, pool[0])
    result["info"].update(warm_up(mine, pool))
    return model, groups, pool, config, mine, eager, wide, result


def write(result, out):
    """The output file (whole, or not there) and the same on the terminal."""
    with open(out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".tmp", out)
    print(json.dumps(result, indent=1))
