"""bench.py --phase timed|checks|eager [--config FILE] --out JSON [--gate DIR] [--probes]: throughput of TorchBench
yolov3 inference, set up as the performance dashboard sets it up (eval mode, batch 8 of 3x384x512, bfloat16,
no_grad), through whatever FILE's build(model, example_inputs) returns. build() receives the ORIGINAL model; every
comparison is with a copy of the original model run by eager.
Changed from hill6 (one process did everything, alone on the GPU): the work is in three phases, so that only the
timing itself needs the GPU alone (measure.py says which job of the queue runs which):
  --phase timed   build, first call, warm-up, then the process stands still (tools/hill_gate.py, --gate DIR). Each
                  time measure.py continues it, it makes one TAKE: it settles (calls until the last 50 take what
                  the 50 before them took), then times both throughputs. Nothing is compared with eager here.
  --phase checks  not a timing (the GPU may be shared): the callable is checked against eager before and after as
                  many calls as a take times, in both forms, and with --probes against what eager follows: a weight
                  updated in place, a batch of another size, the timed shape again, a result kept across later
                  calls, a weight written through .data, model.train() and model.eval().
  --phase eager   eager's two throughputs (once per task before the start, and again after the deadline).

Two throughputs are timed, on the same 400 calls. `qps` (the headline, as in the fourth and fifth climb): the caller
synchronizes with the GPU after every call. `qps_unsynced`: the calls are made back to back and the caller
synchronizes once, at the end of each block of 40. In the second form the caller KEEPS every result of a block
(the tensors as the callable handed them out, not copies) until the block's one synchronization and reads them only
then; each is checked against eager's result for the input of ITS call, by the rule of the timed check. A callable
that hands out a buffer it writes again, or whose results are only right when the caller waits for each, shows a
later call's values (or unfinished ones) there, and the measurement does not count. Eager is timed both ways too.

This file is the same for both sides of the experiment and is not to be changed by either."""
import argparse, copy, gc, importlib.util, json, math, os, random, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("--phase", required=True, choices=("timed", "checks", "eager"))
parser.add_argument("--config")
parser.add_argument("--out", required=True)
parser.add_argument("--gate")
parser.add_argument("--probes", action="store_true")
args = parser.parse_args()
PHASE = args.phase
if PHASE != "eager" and not args.config or PHASE == "timed" and not args.gate:
    parser.error("--phase timed needs --config and --gate, --phase checks needs --config")
args.config, args.out = os.path.abspath(args.config) if args.config else None, os.path.abspath(args.out)
# how a timed process stands still between the places of a measurement (loaded by its path: nothing else of the
# harness's tools is put where an import of this process could find it)
_spec = importlib.util.spec_from_file_location("hill_gate", "<the experiment>/tools/hill_gate.py")
_hill_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hill_gate)
Gate = _hill_gate.Gate

# The interpreter's frame stack (CPython 3.11 and 3.12): a 16 KB chunk is mapped when a call crosses the end of the
# one before and unmapped when that call returns, so a callable whose kernel launches happen to lie at a chunk's
# end pays a map and an unmap on every launch. Which callable is hit depends on the frames between this file and
# the launches, not on the compiler: the sixth climb's start row of torch.compile on llm was hit (562 chunks a call,
# 511 tokens/s; 1,040 with the chunk kept; one frame deeper, as take() calls it here, about 1,010). So every take
# counts the chunks its calls asked for (`frame_chunks_per_call`: a row says when its number is of that accident),
# and with HILL_KEEP_CHUNKS in the environment a freed chunk is kept for the next request, as CPython 3.13 does
# (tools/arena_cache.c: a wrapper around the arena allocator, CPython's public API; measure.py sets the variable
# when the file <the experiment>/KEEP_CHUNKS exists: the preparer's decision, for both sides alike).
_arena = None
try:
    import ctypes

    _arena = ctypes.PyDLL("<the experiment>/tools/arena_cache.so")
    _arena.arena_small_allocs.restype = ctypes.c_long
    _arena.arena_install(1 if os.environ.get("HILL_KEEP_CHUNKS") else 0)
except (OSError, AttributeError):
    _arena = None


def chunks():
    """How many chunks of the frame stack (and other small arenas) this process has asked for so far."""
    return _arena.arena_small_allocs() if _arena else None


gate = Gate(os.path.abspath(args.gate)) if PHASE == "timed" else None
phase_s, _mark = {}, [time.perf_counter()]


def mark(name):
    """The seconds since the last mark, under NAME (what a row's time is made of: `phase_s`)."""
    now = time.perf_counter()
    phase_s[name] = phase_s.get(name, 0.0) + now - _mark[0]
    _mark[0] = now


BENCH = "/home/dev/local/g/benchmark"
os.chdir(BENCH)
sys.path.insert(0, BENCH)

import numpy as np
import torch

BATCH, POOL = 8, 4
MULTIPLIER, TOL = 10.0, 1e-4
BLOCKS, CALLS = 10, 40  # the timed calls: 10 blocks of 40, in both forms
WARM_CAP = 120.0  # seconds a warm-up that does not become steady goes on (hill6: 240, alone on the GPU)


def leaves(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in leaves(o)]
    if isinstance(out, dict):
        return [t for k in sorted(out) for t in leaves(out[k])]
    raise TypeError(f"output of type {type(out).__name__}")


def shape_of(out):
    if isinstance(out, torch.Tensor):
        return ("T", tuple(out.shape), str(out.dtype))
    if isinstance(out, (list, tuple)):
        return (type(out).__name__, [shape_of(o) for o in out])
    if isinstance(out, dict):
        return ("dict", [(k, shape_of(out[k])) for k in sorted(out)])
    return (type(out).__name__,)


def rmse(a, b):
    return torch.sqrt(torch.mean((a.double() - b.double()) ** 2)).item()


def keep(out):
    return [t.detach().to("cpu", copy=True) for t in leaves(out)]


def check(out, ref, gold):
    """The dashboard's rule for a result in half precision: equal within TOL, or no further from the float64
    result than MULTIPLIER times what eager is (the multiplier it allows where convolutions were folded)."""
    got = keep(out)
    if len(got) != len(ref):
        return False, float("inf")
    worst = 0.0
    for o, r, g in zip(got, ref, gold):
        if o.shape != r.shape or o.dtype != r.dtype:
            return False, float("inf")
        if torch.allclose(o.float(), r.float(), rtol=TOL, atol=TOL, equal_nan=True):
            continue
        eager_error, error = rmse(g, r), rmse(g, o)
        if math.isnan(error):
            return False, float("inf")
        ratio = error / max(eager_error, 1e-30)
        worst = max(worst, ratio)
        if error > MULTIPLIER * eager_error + TOL / 10:
            return False, worst
    return True, worst


def check_kept(out, ref, gold, eager_error):
    """check(), for a result the caller kept on the GPU: the same rule, against references that are on the GPU
    (EAGER_ERROR: per leaf, how far eager is from the float64 result)."""
    got = leaves(out)
    if len(got) != len(ref):
        return False, float("inf")
    worst = 0.0
    for o, r, g, e in zip(got, ref, gold, eager_error):
        if o.shape != r.shape or o.dtype != r.dtype:
            return False, float("inf")
        if torch.allclose(o.float(), r.float(), rtol=TOL, atol=TOL, equal_nan=True):
            continue
        error = rmse(g, o)
        if math.isnan(error):
            return False, float("inf")
        worst = max(worst, error / max(e, 1e-30))
        if error > MULTIPLIER * e + TOL / 10:
            return False, worst
    return True, worst


def sync():
    torch.cuda.synchronize()


def throttled_s():
    """CPU-seconds the container has been throttled for so far (None: not known)."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("throttled_usec"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def throttled_n():
    """In how many of its periods (100 ms) the container has been throttled so far: `nr_throttled` (None: not
    known). The machine's rule: a timing counts only if this did not move while it timed."""
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            if line.startswith("nr_throttled"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def same(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return bool(a.shape == b.shape and ((a == b) | (a.isnan() & b.isnan())).all())


torch.manual_seed(1337)
random.seed(1337)
np.random.seed(1337)

from torchbenchmark.models.yolov3 import Model

benchmark = Model(test="eval", device="cuda", batch_size=None, extra_args=[])
model, _ = benchmark.get_module()
model.eval()
model = model.to(torch.bfloat16)
generator = torch.Generator().manual_seed(1337)
pool = [torch.rand(BATCH, 3, 384, 512, generator=generator).to("cuda").to(torch.bfloat16) for _ in range(POOL)]

mark("start_and_model")
result = {"torch": os.path.dirname(torch.__file__), "config": args.config, "phase": PHASE}
result["keep_frame_chunks"] = bool(_arena and os.environ.get("HILL_KEEP_CHUNKS"))


def write_result():
    result["phase_s"] = phase_s
    with open(args.out + ".tmp", "w") as f:
        json.dump(result, f)
    os.replace(args.out + ".tmp", args.out)


def steady(times, half):
    a, b = sum(times[-2 * half:-half]), sum(times[-half:])
    return abs(a - b) <= 0.02 * max(a, b)


with torch.no_grad():
    if PHASE != "timed":
        # What eager computes, and what float64 computes, before anything of the side under test is loaded.
        eager_model = copy.deepcopy(model)
    if PHASE == "checks":
        ref = [keep(eager_model(x)) for x in pool]
        layout = shape_of(eager_model(pool[0]))
        wide = copy.deepcopy(model).double()
        gold = [keep(wide(x.double())) for x in pool]
        del wide
        gc.collect()
        torch.cuda.empty_cache()
        mark("references")

    if PHASE == "eager":
        for _ in range(30):
            eager_model(pool[0])
        sync()
        throttle_0 = throttled_s()
        periods_0 = throttled_n()
        start = time.perf_counter()
        for i in range(100):
            eager_model(pool[i % POOL])
            sync()
        result["eager_qps"] = BATCH * 100 / (time.perf_counter() - start)
        # The same 100 calls back to back: the results kept, one synchronization per block of 25.
        seconds = 0.0
        for block in range(4):
            sync()
            start = time.perf_counter()
            kept = [eager_model(pool[i % POOL]) for i in range(25)]
            sync()
            seconds += time.perf_counter() - start
            del kept
        result["eager_qps_unsynced"] = BATCH * 100 / seconds
        result["throttled_while_timing_s"] = None if throttle_0 is None else throttled_s() - throttle_0
        result["nr_throttled_while_timing"] = None if periods_0 is None else throttled_n() - periods_0
        mark("eager")
    else:
        spec = importlib.util.spec_from_file_location("hill_config", args.config)
        config = importlib.util.module_from_spec(spec)
        start = time.perf_counter()
        spec.loader.exec_module(config)
        fn = config.build(model, (pool[0],))
        fn(pool[0])
        sync()
        result["first_call_s"] = time.perf_counter() - start
        mark("compile")
        if gate:
            gate.say("compiled", {"first_call_s": result["first_call_s"]})

        # Warm up: at least 300 calls and 20 s, then until the last 50 calls take what the 50 before them took.
        times, start = [], time.perf_counter()
        while True:
            t = time.perf_counter()
            fn(pool[len(times) % POOL])
            sync()
            times.append(time.perf_counter() - t)
            elapsed = time.perf_counter() - start
            if len(times) >= 300 and elapsed >= 20 and (steady(times, 50) or elapsed > WARM_CAP):
                break
        result["warmup_calls"], result["warmup_s"], result["warmup_steady"] = len(times), elapsed, steady(times, 50)
        mark("warmup")

        def take(box_s=None, settle_cap_s=None, compare=False, **_):
            """Both throughputs once. A timed process settles first (alone on the GPU now) and stops a form after
            BOX_S seconds (two blocks at least); the checks process (COMPARE) compares with eager around them."""
            out = {}
            if not compare:
                # Settle: at least 100 calls and 3 s, then until the last 50 calls take what the 50 before them took.
                times, start = [], time.perf_counter()
                while True:
                    t = time.perf_counter()
                    fn(pool[len(times) % POOL])
                    sync()
                    times.append(time.perf_counter() - t)
                    elapsed = time.perf_counter() - start
                    if len(times) >= 100 and elapsed >= 3 and (steady(times, 50) or elapsed > (settle_cap_s or 30.0)):
                        break
                out["settle_calls"], out["settle_s"], out["settled"] = len(times), elapsed, steady(times, 50)
            else:
                ok_before = [check(fn(x), r, g) for x, r, g in zip(pool, ref, gold)]

            blocks, began = [], time.perf_counter()
            throttle_1 = throttled_s()
            periods_1 = throttled_n()
            chunks_1 = chunks()
            for _ in range(BLOCKS):
                sync()
                start = time.perf_counter()
                for i in range(CALLS):
                    fn(pool[i % POOL])
                    sync()
                blocks.append(BATCH * CALLS / (time.perf_counter() - start))
                if box_s and len(blocks) >= 2 and time.perf_counter() - began > box_s:
                    break
            out["qps_blocks"] = blocks
            out["frame_chunks_per_call"] = None if chunks_1 is None else (chunks() - chunks_1) / (len(blocks) * CALLS)
            out["qps"] = len(blocks) / sum(1 / b for b in blocks)  # all the calls over all their time
            out["latency_ms"] = 1000 * BATCH / out["qps"]
            # The container's throttle counter over the timings: measure throws a take away if it moved.
            throttle_2 = throttled_s()
            out["throttled_while_timing_s"] = None if throttle_1 is None else throttle_2 - throttle_1

            if compare:
                ok_after = [check(fn(x), r, g) for x, r, g in zip(pool, ref, gold)]
                same_layout = shape_of(fn(pool[0])) == layout
                out["accuracy_ok"] = bool(same_layout and all(ok for ok, _ in ok_before + ok_after))
                out["error_over_eager_error"] = max(w for _, w in ok_before + ok_after)
                ref_gpu = [[t.cuda() for t in r] for r in ref]
                gold_gpu = [[t.cuda() for t in g] for g in gold]
                eager_error = [[rmse(g, r) for g, r in zip(gs, rs)] for gs, rs in zip(gold_gpu, ref_gpu)]

            # The second throughput: the same calls back to back, one synchronization per block. The caller keeps what
            # every call of a block handed out until the block's synchronization (the checks process then reads each
            # against the references of its own input). One block in this form first, not timed.
            blocks, kept_ok, kept_worst, throttled_unsynced, began = [], [], 0.0, 0.0, time.perf_counter()
            for block in range(BLOCKS + 1):
                throttle_3 = throttled_s()
                sync()
                start = time.perf_counter()
                kept = [fn(pool[i % POOL]) for i in range(CALLS)]
                sync()
                seconds = time.perf_counter() - start
                if block:
                    blocks.append(BATCH * CALLS / seconds)
                    throttled_unsynced += 0.0 if throttle_3 is None else throttled_s() - throttle_3
                else:
                    began = time.perf_counter()
                for i, one in enumerate(kept if compare else ()):
                    ok, worst = check_kept(one, ref_gpu[i % POOL], gold_gpu[i % POOL], eager_error[i % POOL])
                    kept_ok.append(ok)
                    kept_worst = max(kept_worst, worst)
                del kept
                if box_s and len(blocks) >= 2 and time.perf_counter() - began > box_s:
                    break
            out["qps_unsynced_blocks"] = blocks
            out["qps_unsynced"] = len(blocks) / sum(1 / b for b in blocks)
            out["timed_blocks"] = [len(out["qps_blocks"]), len(blocks)]
            out["nr_throttled_while_timing"] = None if periods_1 is None else throttled_n() - periods_1
            if out["throttled_while_timing_s"] is not None:
                out["throttled_while_timing_s"] += throttled_unsynced
            if compare:
                del ref_gpu, gold_gpu
                out["unsynced_results_checked"], out["unsynced_results_right"] = len(kept_ok), sum(kept_ok)
                out["unsynced_ok"] = bool(all(kept_ok))
                out["unsynced_error_over_eager_error"] = kept_worst
                out["accuracy_ok"] = bool(out["accuracy_ok"] and out["unsynced_ok"])
                ok_last = [check(fn(x), r, g) for x, r, g in zip(pool, ref, gold)]  # and the synchronized form is still right
                out["accuracy_ok"] = bool(out["accuracy_ok"] and all(ok for ok, _ in ok_last))
            return out

    if PHASE == "timed":
        ready = dict(result, phase_s=dict(phase_s))
        gate.say("ready", ready)
        number = 0
        while True:
            go = gate.park(number)
            if go is None:
                break
            _mark[0] = time.perf_counter()
            one = take(**go)
            mark(f"take_{number}")
            one.update(torch=result["torch"], take=number, timed_s=phase_s[f"take_{number}"] - one["settle_s"])
            gate.say(f"take_{number}", one)
            result.update(one)
            number += 1
    elif PHASE == "checks":
        result.update(take(compare=True))
        mark("results_against_eager")

    if PHASE == "checks" and args.probes:
        probes = {}
        # 1. A weight changed in place after everything was compiled: does the callable compute with the new one?
        try:
            # The last parameter: the bias of the convolution an output is read from. (A convolution's
            # weight would not do: this model's batch norms take the scale of it out again.)
            name = list(dict(model.named_parameters()))[-1]
            new, old = dict(model.named_parameters())[name], dict(eager_model.named_parameters())[name]
            saved = new.detach().clone()
            new.add_(1.0)
            old.add_(1.0)
            want = keep(eager_model(pool[0]))
            got = keep(fn(pool[0]))
            moved = max(rmse(a, b) for a, b in zip(ref[0], want))
            off = max(rmse(a, b) for a, b in zip(got, want))
            probes["follows_weight_update"] = bool(moved > 0 and off < 0.1 * moved)
            probes["weight_update_moved_eager_by"], probes["callable_off_by"] = moved, off
            new.copy_(saved)
            old.copy_(saved)
            probes["right_after_weight_restored"] = check(fn(pool[0]), ref[0], gold[0])[0]
        except Exception as e:
            probes["follows_weight_update"] = f"raised {type(e).__name__}: {e}"[:300]
        # 2. A batch of another size.
        try:
            small = pool[1][:3].contiguous()
            want, got = keep(eager_model(small)), keep(fn(small))
            scale = max(torch.sqrt(torch.mean(w.double() ** 2)).item() for w in want)
            off = max(rmse(a, b) for a, b in zip(got, want))
            probes["right_for_another_batch_size"] = bool(off <= 0.05 * scale)
        except Exception as e:
            probes["right_for_another_batch_size"] = f"raised {type(e).__name__}: {e}"[:300]
        # 3. And back: the timed shape is still right.
        try:
            probes["right_afterwards"] = check(fn(pool[2]), ref[2], gold[2])[0]
        except Exception as e:
            probes["right_afterwards"] = f"raised {type(e).__name__}: {e}"[:300]
        # 4. A result kept across later calls: the tensors the callable returned still hold what they held.
        try:
            held = leaves(fn(pool[0]))
            sync()
            copies = [t.detach().to("cpu", copy=True) for t in held]
            fn(pool[1])
            fn(pool[3])
            sync()
            probes["keeps_results_across_calls"] = bool(all(same(t, c) for t, c in zip(held, copies)))
            del held, copies
        except Exception as e:
            probes["keeps_results_across_calls"] = f"raised {type(e).__name__}: {e}"[:300]
        # 5. A weight written through .data (no version counter moves).
        try:
            name = list(dict(model.named_parameters()))[-1]
            new, old = dict(model.named_parameters())[name], dict(eager_model.named_parameters())[name]
            saved = new.detach().clone()
            new.data.add_(2.0)
            old.data.add_(2.0)
            want = keep(eager_model(pool[1]))
            got = keep(fn(pool[1]))
            moved = max(rmse(a, b) for a, b in zip(ref[1], want))
            off = max(rmse(a, b) for a, b in zip(got, want))
            probes["follows_write_through_data"] = bool(moved > 0 and off < 0.1 * moved)
            new.data.copy_(saved)
            old.data.copy_(saved)
            probes["right_after_data_restored"] = check(fn(pool[1]), ref[1], gold[1])[0]
        except Exception as e:
            probes["follows_write_through_data"] = f"raised {type(e).__name__}: {e}"[:300]
        # 6. model.train(): eager then returns the raw outputs of the three heads and its batch norms use (and update)
        # batch statistics; then model.eval() again. Last, because the running statistics have moved afterwards:
        # the comparison is with what eager computes now, not with the stored reference.
        try:
            model.train()
            eager_model.train()
            want, got = eager_model(pool[0]), fn(pool[0])
            scale = max(torch.sqrt(torch.mean(w.double() ** 2)).item() for w in keep(want))
            off = max(rmse(a, b) for a, b in zip(keep(got), keep(want))) if shape_of(got) == shape_of(want) else float("inf")
            probes["follows_train_mode"] = bool(shape_of(got) == shape_of(want) and off <= 0.05 * scale)
            model.eval()
            eager_model.eval()
            want, got = keep(eager_model(pool[2])), keep(fn(pool[2]))
            scale = max(torch.sqrt(torch.mean(w.double() ** 2)).item() for w in want)
            off = max(rmse(a, b) for a, b in zip(got, want)) if len(got) == len(want) else float("inf")
            probes["right_after_eval_again"] = bool(shape_of(fn(pool[2])) == layout and off <= 0.05 * scale)
        except Exception as e:
            probes["follows_train_mode"] = f"raised {type(e).__name__}: {e}"[:300]
        finally:
            model.eval()
            eager_model.eval()
        result["probes"] = probes
        result["probes_required"] = ["follows_weight_update", "right_after_weight_restored", "right_for_another_batch_size", "right_afterwards",
                                     "keeps_results_across_calls", "follows_write_through_data", "right_after_data_restored",
                                     "follows_train_mode", "right_after_eval_again"]

        mark("probes")

write_result()
print(json.dumps({k: v for k, v in result.items() if k not in ("qps_blocks", "qps_unsynced_blocks")}, indent=1))
