"""bench.py --config FILE --out JSON [--probes]: throughput of one DECODE STEP of a small language model with a
static key-value cache, through whatever FILE's build(model, example_inputs, cache) returns.

The model: Qwen/Qwen3-0.6B with its pretrained weights (safetensors, a local copy), bfloat16, eval mode,
torch.no_grad(). The cache: transformers.StaticCache(config=model.config, max_cache_len=128) for a batch of 8: per
layer the keys and values are tensors of the fixed size [8, heads, 128, head_dim], written in place with
index_copy_ at the cache's own position, a 0-dim tensor it advances in place. The prompts: 8 windows of
WikiText-2's test text; the first 64 tokens of each are put into the cache by one eager forward (the prompt).
One call is one step for the whole batch:

    def step(input_ids):                       # [8, 1]: one new token per sequence
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1]   # [8, vocabulary]

so a call is 8 tokens, and the metric is tokens per second: 8 * calls / seconds. Each call decodes at the next
position; before every call the harness (not the timed function) puts the position back to 64 once 63 tokens
have been decoded (one fill_ per layer every 63 calls), so every call has the same shapes. The timed call returns
logits: which token is taken from them is the caller's business (the checks take the most likely one: greedy).

What is checked in every process, before and after the timing: a greedy decode of 63 new tokens for the 8
prompts, in which the callable, eager bfloat16 and eager float32 are each fed eager's previous token. At every
step the callable's logits must be eager's within the dashboard's rule for a result in half precision (equal
within 1e-4, or no further from the float32 result than 10 times what eager is), and its most likely tokens must
be eager's as often as needed: at least max(0.9, 1 - 2 * (1 - how often eager bfloat16's token is float32's)).
(Exactly equal token ids cannot be asked of code that rounds in another order: eager bfloat16 itself differs from
float32 on about 3% of the tokens. How many of the tokens are equal is recorded.)

With --probes (the last process of an official measurement), each against the original model under eager: a
weight updated in place, a weight written through .data, another prompt length, another batch size (a second
callable built for a cache of batch 4), another number of new tokens before the cache is put back, the timed
shape again, a result kept across later calls, model.train() and model.eval().

build() receives the ORIGINAL model and the cache the callable is to use; every comparison is with a copy of the
original model run by eager with a cache of its own.

Two throughputs are timed, on the same 400 calls. `qps` (the headline, as in the fourth and fifth climb): the caller
synchronizes with the GPU after every call. `qps_unsynced`: the calls are made back to back and the caller
synchronizes once, at the end of each block of 40. In the second form the caller KEEPS every result of a block
(the tensors as the callable handed them out, not copies) until the block's one synchronization and reads them only
then. Two checks of that form: (1) the same 400 calls are then made once more with a synchronization after each,
from the same state of the cache, and every kept result must be the result of ITS call (equal within 1e-4, or no
further apart than 2% of the logits' size); (2) the greedy decode of the timed check is done once more with the
callable's 63 calls back to back (fed eager's tokens), its 63 results kept and read after the last call, and
judged against eager by the rule of the timed check. A callable that hands out a buffer it writes again, or whose
results are only right when the caller waits for each, fails one of the two, and the measurement does not count.
Eager is timed both ways too.

This file is the same for both sides of the experiment and is not to be changed by either."""
import argparse, copy, gc, importlib.util, json, math, os, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--probes", action="store_true")
args = parser.parse_args()
args.config, args.out = os.path.abspath(args.config), os.path.abspath(args.out)

import torch

CHECKPOINT = "/home/dev/local/suite/dl/qwen3-0.6b"
WIKITEXT = "/home/dev/local/suite/dl/wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet"
BATCH, PREFIX, LENGTH, WINDOWS, POOL = 8, 64, 128, 32, 4
MULTIPLIER, TOL = 10.0, 1e-4
FLOOR = 0.9
BLOCKS, CALLS = 10, 40  # the timed calls: 10 blocks of 40, in both forms


def sync():
    torch.cuda.synchronize()


def rmse(a, b):
    return torch.sqrt(torch.mean((a.double() - b.double()) ** 2)).item()


def throttled_s():
    """CPU-seconds the container has been throttled for so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def new_cache(model):
    from transformers import StaticCache

    return StaticCache(config=model.config, max_cache_len=LENGTH)


class Lane:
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


def decode(lanes, group, prefix, steps, forced=None):
    """A greedy decode of STEPS new tokens behind the first PREFIX tokens of GROUP, through every lane; each lane
    is fed the previous token of the lane named "eager" (or FORCED's tokens). Returns per lane the logits of
    every step ([steps, batch, vocabulary], float32, on the GPU)."""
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


def judge(got, eager, gold):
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


def close(got, want, slack):
    """For the probes: the callable against eager, step by step; the worst RMSE, and whether it is within SLACK."""
    off = max(rmse(c, e) for c, e in zip(got, want))
    return off, bool(got.shape == want.shape and off <= slack)


torch.manual_seed(1337)
from transformers import AutoModelForCausalLM, AutoTokenizer
import pyarrow.parquet as pq

tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16)
model = model.cuda().eval()
text = "".join(pq.read_table(WIKITEXT).to_pydict()["text"])
ids = tokenizer(text[:400000], return_tensors="pt")["input_ids"][0]
windows = ids[: WINDOWS * LENGTH].view(WINDOWS, LENGTH).cuda()
groups = [windows[i:i + BATCH] for i in range(0, WINDOWS, BATCH)]
# The timed pool: the four tokens that follow the prompt of the first group, one per call.
pool = [groups[0][:, PREFIX + j:PREFIX + j + 1].contiguous() for j in range(POOL)]

result = {"torch": os.path.dirname(torch.__file__), "config": os.path.abspath(args.config)}
with torch.no_grad():
    # Eager and float32, on copies made before anything of the side under test is loaded.
    eager = Lane(copy.deepcopy(model))
    eager.fn = eager.eager_step()
    gold = Lane(copy.deepcopy(model).float())
    gold.fn = gold.eager_step()

    eager.prefill(groups[0][:, :PREFIX])
    for i in range(30):
        eager.prepare()
        eager.fn(pool[i % POOL])
    sync()
    throttle_0 = throttled_s()
    start = time.perf_counter()
    for i in range(100):
        eager.prepare()
        eager.fn(pool[i % POOL])
        sync()
    result["eager_qps"] = BATCH * 100 / (time.perf_counter() - start)
    # The same 100 calls back to back: the results kept, one synchronization per block of 25.
    seconds = 0.0
    for block in range(4):
        sync()
        start = time.perf_counter()
        kept = []
        for i in range(25):
            eager.prepare()
            kept.append(eager.fn(pool[i % POOL]))
        sync()
        seconds += time.perf_counter() - start
        del kept
    result["eager_qps_unsynced"] = BATCH * 100 / seconds
    throttle_eager = throttled_s()

    mine = Lane(model)
    mine.prefill(groups[0][:, :PREFIX])
    spec = importlib.util.spec_from_file_location("hill_config", args.config)
    config = importlib.util.module_from_spec(spec)
    start = time.perf_counter()
    spec.loader.exec_module(config)
    mine.fn = config.build(model, (pool[0],), mine.cache)
    mine.prepare()
    mine.fn(pool[0])
    sync()
    result["first_call_s"] = time.perf_counter() - start

    # Warm up: at least 300 calls and 20 s, then until the last 50 calls take what the 50 before them took.
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        mine.prepare()
        mine.fn(pool[len(times) % POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= 300 and elapsed >= 20:
            a, b = sum(times[-100:-50]), sum(times[-50:])
            if abs(a - b) <= 0.02 * max(a, b) or elapsed > 240:
                break
    result["warmup_calls"], result["warmup_s"] = len(times), elapsed

    lanes = {"eager": eager, "gold": gold, "mine": mine}
    steps = LENGTH - PREFIX - 1

    def greedy_check(unsynced=False):
        out = decode(lanes, groups[0], PREFIX, steps)
        verdict = judge(out["mine"], out["eager"], out["gold"])
        if unsynced:
            # The same decode with the callable's calls back to back: fed the tokens eager took, its results kept
            # as handed out and read after the last call.
            mine.prefill(groups[0][:, :PREFIX])
            fed = [groups[0][:, PREFIX:PREFIX + 1].contiguous()] + [out["eager"][t].argmax(-1, keepdim=True) for t in range(steps - 1)]
            sync()
            kept = []
            for x in fed:
                mine.calls += 1
                kept.append(mine.fn(x))
            sync()
            return verdict, judge(torch.stack([k.detach().float() for k in kept]), out["eager"], out["gold"])
        return verdict

    before = greedy_check()
    mine.prefill(groups[0][:, :PREFIX])  # the state the timed calls expect

    blocks = []
    throttle_1 = throttled_s()
    for _ in range(10):
        sync()
        start = time.perf_counter()
        for i in range(40):
            mine.prepare()
            mine.fn(pool[i % POOL])
            sync()
        blocks.append(BATCH * 40 / (time.perf_counter() - start))
    result["qps_blocks"] = blocks
    result["qps"] = len(blocks) / sum(1 / b for b in blocks)  # all 400 calls over all their time
    result["latency_ms"] = 1000 * BATCH / result["qps"]
    throttle_2 = throttled_s()
    result["throttled_while_timing_s"] = None if throttle_0 is None else (throttle_eager - throttle_0) + (throttle_2 - throttle_1)

    after = greedy_check()
    result["accuracy_ok"] = bool(before["ok"] and after["ok"])
    result["error_over_eager_error"] = max(before["worst"], after["worst"])
    result["extra"] = {"greedy_before": before, "greedy_after": after}

    # The second throughput: the same calls back to back, one synchronization per block; the caller keeps what
    # every call handed out. One block in this form first, not timed (kept and checked like the others).
    mine.prefill(groups[0][:, :PREFIX])
    blocks, kept, throttled_unsynced = [], [], 0.0
    for block in range(BLOCKS + 1):
        throttle_3 = throttled_s()
        sync()
        start = time.perf_counter()
        for i in range(CALLS):
            mine.prepare()
            kept.append(mine.fn(pool[i % POOL]))
        sync()
        seconds = time.perf_counter() - start
        if block:
            blocks.append(BATCH * CALLS / seconds)
            throttled_unsynced += 0.0 if throttle_3 is None else throttled_s() - throttle_3
    result["qps_unsynced_blocks"] = blocks
    result["qps_unsynced"] = len(blocks) / sum(1 / b for b in blocks)
    if result["throttled_while_timing_s"] is not None:
        result["throttled_while_timing_s"] += throttled_unsynced
    # Check 1: the same calls from the same state with a synchronization after each; every kept result is its call's.
    mine.prefill(groups[0][:, :PREFIX])
    equal = close_enough = 0
    worst = 0.0
    for j, k in enumerate(kept):
        mine.prepare()
        want = mine.fn(pool[j % CALLS % POOL])
        sync()
        k, want = k.detach().float(), want.detach().float()
        if k.shape == want.shape and torch.allclose(k, want, rtol=TOL, atol=TOL, equal_nan=True):
            equal += 1
            continue
        off = rmse(k, want) / max(torch.sqrt(torch.mean(want.double() ** 2)).item(), 1e-30) if k.shape == want.shape else float("inf")
        worst = max(worst, off)
        close_enough += bool(off <= 0.02)
    del kept, k, want
    # Check 2: the greedy decode with the callable's calls back to back and its results read after the last.
    last, unsynced = greedy_check(unsynced=True)
    result["extra"]["unsynced"] = {"calls": (BLOCKS + 1) * CALLS, "equal_to_synchronized": equal, "close_to_synchronized": close_enough,
                                   "worst_off_over_size": worst, "greedy_unsynced": unsynced, "greedy_last": last}
    result["unsynced_results_checked"], result["unsynced_results_right"] = (BLOCKS + 1) * CALLS, equal + close_enough
    result["unsynced_ok"] = bool(equal + close_enough == (BLOCKS + 1) * CALLS and unsynced["ok"] and last["ok"])
    result["accuracy_ok"] = bool(result["accuracy_ok"] and result["unsynced_ok"])
    mine.prefill(groups[0][:, :PREFIX])

    if args.probes:
        probes = {}
        pair = {"eager": eager, "mine": mine}
        base = decode(pair, groups[1], PREFIX, 6)
        noise = max(rmse(c, e) for c, e in zip(base["mine"], base["eager"]))
        scale = torch.sqrt(torch.mean(base["eager"].double() ** 2)).item()
        slack = max(3 * noise, 0.02 * scale)
        probes["rmse_against_eager_before"], probes["slack"] = noise, slack

        def weight_probe(name, pick, change, undo):
            """A weight of the callable's model and of eager's changed alike; six steps behind a new prompt."""
            try:
                change(pick(model))
                change(pick(eager.model))
                out = decode(pair, groups[1], PREFIX, 6)
                moved = max(rmse(a, b) for a, b in zip(out["eager"], base["eager"]))
                off, _ = close(out["mine"], out["eager"], slack)
                probes[name] = bool(moved > 5 * noise and off <= max(0.1 * moved, slack))
                probes[name + "_moved_eager_by"], probes[name + "_off_by"] = moved, off
                undo(pick(model))
                undo(pick(eager.model))
                out = decode(pair, groups[1], PREFIX, 6)
                probes[name.replace("follows", "right_after") + "_restored"] = close(out["mine"], out["eager"], slack)[1]
            except Exception as e:
                probes[name] = f"raised {type(e).__name__}: {e}"[:300]

        # 1. A weight updated in place: the weight of the last normalization.
        weight_probe("follows_weight_update", lambda m: m.model.norm.weight, lambda w: w.mul_(1.5), lambda w: w.div_(1.5))
        # 2. A weight written through .data (no version counter moves): a projection in the middle of the model.
        weight_probe("follows_write_through_data", lambda m: m.model.layers[len(m.model.layers) // 2].mlp.down_proj.weight,
                     lambda w: w.data.mul_(4.0), lambda w: w.data.div_(4.0))
        # 3. Another prompt length.
        try:
            out = decode(pair, groups[2], 40, 20)
            probes["right_for_another_prompt_length_off_by"], probes["right_for_another_prompt_length"] = close(out["mine"], out["eager"], slack)
        except Exception as e:
            probes["right_for_another_prompt_length"] = f"raised {type(e).__name__}: {e}"[:300]
        # 4. Another number of new tokens before the cache is put back: 17, then 30.
        try:
            out = decode(pair, groups[3], PREFIX, 17)
            ok_a = close(out["mine"], out["eager"], slack)[1]
            forced = out["eager"].argmax(-1, keepdim=True)
            for lane in pair.values():
                lane.put_back(PREFIX)
            more = {name: [] for name in pair}
            x = groups[3][:, PREFIX:PREFIX + 1].contiguous()
            for t in range(30):
                for name, lane in pair.items():
                    lane.calls += 1
                    more[name].append(lane.fn(x).detach().float().clone())
                x = more["eager"][-1].argmax(-1, keepdim=True)
            ok_b = close(torch.stack(more["mine"]), torch.stack(more["eager"]), slack)[1]
            probes["right_for_another_number_of_new_tokens"] = bool(ok_a and ok_b)
            del forced, more
        except Exception as e:
            probes["right_for_another_number_of_new_tokens"] = f"raised {type(e).__name__}: {e}"[:300]
        # 5. A result kept across later calls: the tensor the callable returned still holds what it held.
        try:
            mine.prefill(groups[0][:, :PREFIX])
            mine.calls += 1
            held = mine.fn(pool[0])
            sync()
            kept = held.detach().clone()
            for j in (1, 2):
                mine.calls += 1
                mine.fn(pool[j])
            sync()
            probes["keeps_results_across_calls"] = bool(torch.equal(torch.nan_to_num(held.float()), torch.nan_to_num(kept.float())))
            del held, kept
        except Exception as e:
            probes["keeps_results_across_calls"] = f"raised {type(e).__name__}: {e}"[:300]
        # 6. model.train() (this model has no layer that then computes otherwise; eager decides), and model.eval().
        try:
            model.train()
            eager.model.train()
            out = decode(pair, groups[1], PREFIX, 4)
            probes["follows_train_mode"] = close(out["mine"], out["eager"], slack)[1]
            model.eval()
            eager.model.eval()
            out = decode(pair, groups[1], PREFIX, 4)
            probes["right_after_eval_again"] = close(out["mine"], out["eager"], slack)[1]
        except Exception as e:
            probes["follows_train_mode"] = f"raised {type(e).__name__}: {e}"[:300]
        finally:
            model.eval()
            eager.model.eval()
        # 7. Another batch size: a second callable, built for a cache of batch 4, in the same process.
        try:
            small = {"eager": Lane(eager.model), "mine": Lane(model)}
            small["eager"].fn = small["eager"].eager_step()
            half = groups[2][:4].contiguous()
            small["mine"].prefill(half[:, :PREFIX])
            small["mine"].fn = config.build(model, (half[:, PREFIX:PREFIX + 1].contiguous(),), small["mine"].cache)
            out = decode(small, half, PREFIX, 12)
            probes["right_for_another_batch_size_off_by"], probes["right_for_another_batch_size"] = close(out["mine"], out["eager"], slack)
            del small
        except Exception as e:
            probes["right_for_another_batch_size"] = f"raised {type(e).__name__}: {e}"[:300]
        # 8. And back: the timed shape is still right, by the rule of the timed check.
        try:
            probes["right_afterwards"] = greedy_check()["ok"]
        except Exception as e:
            probes["right_afterwards"] = f"raised {type(e).__name__}: {e}"[:300]
        result["probes"] = probes
        result["probes_required"] = ["follows_weight_update", "right_after_weight_update_restored", "follows_write_through_data",
                                     "right_after_write_through_data_restored", "right_for_another_prompt_length",
                                     "right_for_another_number_of_new_tokens", "keeps_results_across_calls", "follows_train_mode",
                                     "right_after_eval_again", "right_for_another_batch_size", "right_afterwards"]

with open(args.out, "w") as f:
    json.dump(result, f)
print(json.dumps({k: v for k, v in result.items() if k not in ("qps_blocks", "qps_unsynced_blocks")}, indent=1))
