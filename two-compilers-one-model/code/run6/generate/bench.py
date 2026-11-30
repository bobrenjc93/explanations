"""bench.py --config FILE --out JSON [--probes]: throughput of GREEDY DECODING WITH EARLY EXIT (task `generate`),
in new tokens per second, through whatever FILE's build(model, example_inputs, generator) returns.

The model: DistilGPT2 with its pretrained weights (safetensors, a local copy), float32, eval mode,
torch.no_grad(). The program: stock.py's `Greedy`: 16 prompts of 32 tokens (windows of WikiText-2's test text) go
through the model once, then one token per sequence and step, up to 48 new tokens; a sequence that produces a stop
token (one of four ways a sentence ends) leaves the batch, the key-value cache is cut down to the sequences still
running, and the loop ends when none is left. One call is one batch of prompts decoded to the end:

    def generate(prompts):                      # [16, 32] token ids
        return generator(prompts)               # (tokens [16, 48], lengths [16])

The metric is new tokens per second: the tokens eager produces for the batches called (about 17 per sequence),
over the time of the calls. Sixteen batches of prompts are called in turn, in the warm-up and in the timing: the
number is a steady state. (That the speed holds for prompts the callable has NOT seen, where other sizes come out
of the data, is check 4 of TASK.md, acc/after.py.)

What is checked in every process, before and after the timing: for each of the sixteen batches the callable's tokens
and lengths against eager's by the rule of task_common.py (token ids equal to eager's; behind a near-tie of
eager's own decision, a margin under 1e-3 between its two most likely tokens, a sequence may part from eager's; at
least 95% of the sequences are eager's whole).

With --probes (the last process of an official measurement), each against the original model and generator under
eager: a weight updated in place, a weight written through .data, another batch size, another prompt length, the
timed shape again, a result kept across later calls, the generator's `max_new_tokens` edited (6), its `stop_ids`
replaced by another tensor.

build() receives the ORIGINAL model and the ORIGINAL generator object; every comparison is with a copy of the
original model under eager, with a generator of its own.

Two throughputs are timed, on the same 80 calls (five times round the sixteen batches). `qps` (the headline): the caller synchronizes with the GPU after
every call. `qps_unsynced`: the calls are made back to back and the caller synchronizes once, at the end of each
block of 8. In the second form the caller KEEPS every result of a block (the tensors as the callable handed them
out, not copies) until the block's one synchronization and reads them only then; each is judged against eager's
reference for the prompts of ITS call. A callable that hands out a buffer it writes again, or whose results are
only right when the caller waits for each, fails there, and the measurement does not count. Eager is timed both
ways too.

This file is the same for both sides of the experiment and is not to be changed by either."""
import argparse, copy, json, os, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--probes", action="store_true")
args = parser.parse_args()
args.config, args.out = os.path.abspath(args.config), os.path.abspath(args.out)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_common as C

torch = C.use_torch()
BLOCKS, CALLS = 10, 8  # the timed calls: 10 blocks of 8, in both forms
sync = C.sync


def throttled_s():
    """CPU-seconds the container has been throttled for so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


model, groups, stop, pad = C.load()
pool = [C.prompts_of(g) for g in groups[:C.POOL]]  # the sixteen timed batches; the warm-up goes round them too
result = {"torch": os.path.dirname(torch.__file__), "config": os.path.abspath(args.config)}
with torch.no_grad():
    # Eager, on a copy made before anything of the side under test is loaded, and its reference for the pool.
    eager_model = copy.deepcopy(model)
    eager = C.generator_for(eager_model, stop, pad)
    ref = [C.reference(eager, x) for x in pool]
    new_tokens = [r["new_tokens"] for r in ref]
    result["new_tokens_per_call"] = sum(new_tokens) / len(new_tokens)

    def tokens_of(first, calls):
        return sum(new_tokens[(first + i) % C.POOL] for i in range(calls))

    for i in range(4):
        eager(pool[i % C.POOL])
    sync()
    throttle_0 = throttled_s()
    start = time.perf_counter()
    for i in range(C.POOL):
        eager(pool[i])
        sync()
    result["eager_qps"] = tokens_of(0, C.POOL) / (time.perf_counter() - start)
    # The same 16 calls back to back: the results kept, one synchronization per block of 8.
    seconds = 0.0
    for block in range(2):
        sync()
        start = time.perf_counter()
        kept = [eager(pool[CALLS * block + i]) for i in range(CALLS)]
        sync()
        seconds += time.perf_counter() - start
        del kept
    result["eager_qps_unsynced"] = tokens_of(0, C.POOL) / seconds
    throttle_eager = throttled_s()

    generator = C.generator_for(model, stop, pad)
    config = C.load_config(args.config)
    start = time.perf_counter()
    fn = config.build(model, (pool[0],), generator)
    fn(pool[0])
    sync()
    result["first_call_s"] = time.perf_counter() - start

    # Warm up: at least 64 calls (four times round the batches) and 20 s, then until the last 16 calls take what the 16 before them took.
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        fn(pool[len(times) % C.POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= 64 and elapsed >= 20:
            a, b = sum(times[-32:-16]), sum(times[-16:])
            if abs(a - b) <= 0.02 * max(a, b) or elapsed > 240:
                break
    result["warmup_calls"], result["warmup_s"] = len(times), elapsed

    def timed_check():
        return [C.judge(fn(x), r) for x, r in zip(pool, ref)]

    before = timed_check()
    blocks = []
    throttle_1 = throttled_s()
    for block in range(BLOCKS):
        sync()
        start = time.perf_counter()
        for i in range(CALLS):
            fn(pool[(CALLS * block + i) % C.POOL])
            sync()
        blocks.append(tokens_of(CALLS * block, CALLS) / (time.perf_counter() - start))
    result["qps_blocks"] = blocks
    result["qps"] = len(blocks) / sum(1 / b for b in blocks)  # all 80 calls over all their time
    result["latency_ms"] = 1000 * result["new_tokens_per_call"] / result["qps"]
    throttle_2 = throttled_s()
    result["throttled_while_timing_s"] = None if throttle_0 is None else (throttle_eager - throttle_0) + (throttle_2 - throttle_1)
    after = timed_check()
    result["accuracy_ok"] = bool(all(v["ok"] for v in before + after))
    result["error_over_eager_error"] = None
    result["extra"] = {"before": before, "after": after, "rule": {"tie": C.TIE, "needed_whole": C.NEEDED}}

    # The second throughput: the same calls back to back, one synchronization per block; the caller keeps what
    # every call handed out and reads it after the block's synchronization. One block first, not timed, then the
    # 80 timed calls again.
    blocks, kept_ok, throttled_unsynced = [], [], 0.0
    for block in range(BLOCKS + 1):
        first = CALLS * max(block - 1, 0)
        batches = [(pool[(first + i) % C.POOL], ref[(first + i) % C.POOL]) for i in range(CALLS)]
        throttle_3 = throttled_s()
        sync()
        start = time.perf_counter()
        kept = [fn(x) for x, _ in batches]
        sync()
        seconds = time.perf_counter() - start
        if block:
            blocks.append(tokens_of(CALLS * (block - 1), CALLS) / seconds)
            throttled_unsynced += 0.0 if throttle_3 is None else throttled_s() - throttle_3
        kept_ok += [C.judge(out, r)["ok"] for out, (_, r) in zip(kept, batches)]
        del kept
    result["qps_unsynced_blocks"] = blocks
    result["qps_unsynced"] = len(blocks) / sum(1 / b for b in blocks)
    result["unsynced_results_checked"], result["unsynced_results_right"] = len(kept_ok), sum(kept_ok)
    result["unsynced_ok"] = bool(all(kept_ok))
    if result["throttled_while_timing_s"] is not None:
        result["throttled_while_timing_s"] += throttled_unsynced
    last = timed_check()  # and the synchronized form is still right
    result["accuracy_ok"] = bool(result["accuracy_ok"] and result["unsynced_ok"] and all(v["ok"] for v in last))

    if args.probes:
        probes = {}
        MIN_MOVED = 4  # a change must move eager's own answer on at least this many of the 16 sequences

        def follows(name, change, undo, x=None):
            """A change made to the callable's objects and to eager's alike: eager's answer moves, the callable is
            where eager is; undone, it is right again."""
            x = pool[1] if x is None else x
            try:
                was = C.reference(eager, x)
                change(model, generator)
                change(eager_model, eager)
                now = C.reference(eager, x)
                moved, verdict = C.changed(was, now), C.judge(fn(x), now)
                probes[name] = bool(moved >= MIN_MOVED and verdict["ok"])
                probes[name + "_moved_eager_on"], probes[name + "_right"] = moved, verdict.get("right")
            except Exception as e:
                probes[name] = f"raised {type(e).__name__}: {e}"[:300]
            finally:
                try:
                    undo(model, generator)
                    undo(eager_model, eager)
                    probes[name.replace("follows", "right_after") + "_undone"] = C.judge(fn(x), C.reference(eager, x))["ok"]
                except Exception as e:
                    probes[name.replace("follows", "right_after") + "_undone"] = f"raised {type(e).__name__}: {e}"[:300]

        def right(name, x):
            try:
                probes[name] = C.judge(fn(x), C.reference(eager, x))["ok"]
            except Exception as e:
                probes[name] = f"raised {type(e).__name__}: {e}"[:300]

        # 1. A weight updated in place: the output projection of an MLP in the middle.
        follows("follows_weight_update", lambda m, g: m.transformer.h[3].mlp.c_proj.weight.mul_(0.5), lambda m, g: m.transformer.h[3].mlp.c_proj.weight.mul_(2.0))
        # 2. A weight written through .data (no version counter moves): an attention's output projection.
        follows("follows_write_through_data", lambda m, g: m.transformer.h[1].attn.c_proj.weight.data.mul_(0.25), lambda m, g: m.transformer.h[1].attn.c_proj.weight.data.mul_(4.0))
        # 3. Another batch size; 4. another prompt length; 5. and back: the timed shape.
        right("right_for_another_batch_size", C.prompts_of(groups[20], rows=5))
        right("right_for_another_prompt_length", C.prompts_of(groups[21], length=20))
        right("right_afterwards", pool[2])
        # 6. A result kept across later calls: the tensors the callable returned still hold what they held.
        try:
            held = fn(pool[0])
            sync()
            copies = [t.clone() for t in held]
            fn(pool[1])
            fn(pool[3])
            sync()
            probes["keeps_results_across_calls"] = bool(all(torch.equal(t, c) for t, c in zip(held, copies)))
            del held, copies
        except Exception as e:
            probes["keeps_results_across_calls"] = f"raised {type(e).__name__}: {e}"[:300]
        # 7. The generator's attribute edited: fewer new tokens (the results are then [16, 6]: most sequences are cut).
        follows("follows_max_new_tokens", lambda m, g: setattr(g, "max_new_tokens", 6), lambda m, g: setattr(g, "max_new_tokens", C.NEW))
        # 8. The generator's stop tokens replaced by another tensor: only the full stop ends a sequence.
        both = {id(generator): generator.stop_ids, id(eager): eager.stop_ids}
        follows("follows_stop_ids_replaced", lambda m, g: setattr(g, "stop_ids", both[id(g)][:1].clone()), lambda m, g: setattr(g, "stop_ids", both[id(g)]))
        result["probes"] = probes
        result["probes_required"] = ["follows_weight_update", "right_after_weight_update_undone", "follows_write_through_data", "right_after_write_through_data_undone",
                                     "right_for_another_batch_size", "right_for_another_prompt_length", "right_afterwards", "keeps_results_across_calls",
                                     "follows_max_new_tokens", "right_after_max_new_tokens_undone", "follows_stop_ids_replaced", "right_after_stop_ids_replaced_undone"]

with open(args.out, "w") as f:
    json.dump(result, f)
print(json.dumps({k: v for k, v in result.items() if k not in ("qps_blocks", "qps_unsynced_blocks")}, indent=1))
