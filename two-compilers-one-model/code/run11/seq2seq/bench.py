"""bench.py --phase timed|checks|eager [--config FILE] --out JSON [--gate DIR] [--probes]: throughput of GREEDY
GENERATION WITH EARLY EXIT ON AN ENCODER-DECODER MODEL (task `seq2seq`), in new tokens per second, through whatever
FILE's build(model, example_inputs, generator) returns.
The harness's interface is task `generate`'s, unchanged (the phases, the arguments, the keys of --out, the gate):
  --phase timed   eager's token counts for the sixteen batches (the metric's numerator), build, first call, warm-up,
                  then the process stands still (tools/hill_gate.py, --gate DIR). Each time measure.py continues it,
                  it makes one TAKE: it settles (calls until the last 16 take what the 16 before them took), then
                  times both throughputs. Nothing is compared with eager here.
  --phase checks  not a timing (the GPU may be shared): "what is checked", below, around as many calls as a take
                  times, in both forms, and with --probes the probes.
  --phase eager   eager's two throughputs (once per task before the start, and again after the deadline).

The model: t5-small (T5ForConditionalGeneration) with its pretrained weights (safetensors, a local copy), float32,
eval mode, torch.no_grad(). The program: stock.py's `Greedy`: 16 prompts of mixed lengths (a task prefix and one
sentence of WikiText-2's test text each, padded to the longest of the batch, with their attention mask) go through
the encoder once; then the decoder makes one token per sequence and step with its key-value cache, up to
max_new_tokens new tokens; a sequence that produces a stop token (the end of a sequence) has ended, and the loop
ends when every sequence has ended. Sequences do not leave the batch. One call is one batch decoded to the end:

    def generate(input_ids, attention_mask):            # [16, L] token ids and their mask; L differs by batch
        return generator(input_ids, attention_mask)     # (tokens [16, max_new_tokens], lengths [16])

The metric is new tokens per second: the tokens eager produces for the batches called, over the time of the calls.
Sixteen batches of prompts are called in turn, in the warm-up and in the timing: the number is a steady state.
(That the speed holds for prompts the callable has NOT seen is a check after the deadline, TASK.md.)

What is checked (--phase checks), before and after the calls of a take: for each of the sixteen batches the callable's tokens
and lengths against eager's by the rule of task_common.py (token ids equal to eager's; behind a near-tie of
eager's own decision, a margin under 1e-3 between its two most likely tokens, a sequence may part from eager's; at
least 95% of the sequences are eager's whole).

With --probes (the checks process of an official measurement), each against the original model and generator under
eager: a weight of the decoder updated in place, a weight of the encoder written through .data, another batch
size, another prompt length, a timed batch again, a result kept across later calls, the generator's
`max_new_tokens` edited (6), its `stop_ids` replaced by another tensor (three ids), model.train() and model.eval().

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
import importlib.util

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
_spec = importlib.util.spec_from_file_location("hill_gate", "/home/dev/local/hill11/tools/hill_gate.py")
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
# when the file /home/dev/local/hill11/KEEP_CHUNKS exists: the preparer's decision, for both sides alike).
_arena = None
try:
    import ctypes

    _arena = ctypes.PyDLL("/home/dev/local/hill11/tools/arena_cache.so")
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


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_common as C

torch = C.use_torch()
BLOCKS, CALLS = 10, 8  # the timed calls: 10 blocks of 8, in both forms
WARM_CAP = 120.0  # seconds a warm-up that does not become steady goes on (hill6: 240, alone on the GPU)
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


model, groups, stop, pad = C.load()
pool = [C.prompts_of(g) for g in groups[:C.POOL]]  # the sixteen timed batches, each (input_ids, attention_mask); the warm-up goes round them too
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
    # Eager, on a copy made before anything of the side under test is loaded, and its reference for the pool
    # (every phase: the tokens eager produces for a batch are what a call counts for).
    eager_model = copy.deepcopy(model)
    eager = C.generator_for(eager_model, stop, pad)
    ref = [C.reference(eager, x) for x in pool]
    new_tokens = [r["new_tokens"] for r in ref]
    result["new_tokens_per_call"] = sum(new_tokens) / len(new_tokens)
    mark("references")

    def tokens_of(first, calls):
        return sum(new_tokens[(first + i) % C.POOL] for i in range(calls))

    if PHASE == "eager":
        for i in range(4):
            eager(*pool[i % C.POOL])
        sync()
        throttle_0 = throttled_s()
        periods_0 = throttled_n()
        start = time.perf_counter()
        for i in range(C.POOL):
            eager(*pool[i])
            sync()
        result["eager_qps"] = tokens_of(0, C.POOL) / (time.perf_counter() - start)
        # The same 16 calls back to back: the results kept, one synchronization per block of 8.
        seconds = 0.0
        for block in range(2):
            sync()
            start = time.perf_counter()
            kept = [eager(*pool[CALLS * block + i]) for i in range(CALLS)]
            sync()
            seconds += time.perf_counter() - start
            del kept
        result["eager_qps_unsynced"] = tokens_of(0, C.POOL) / seconds
        result["throttled_while_timing_s"] = None if throttle_0 is None else throttled_s() - throttle_0
        result["nr_throttled_while_timing"] = None if periods_0 is None else throttled_n() - periods_0
        mark("eager")
    else:
        generator = C.generator_for(model, stop, pad)
        config = C.load_config(args.config)
        start = time.perf_counter()
        fn = config.build(model, pool[0], generator)
        fn(*pool[0])
        sync()
        result["first_call_s"] = time.perf_counter() - start
        mark("compile")
        if gate:
            gate.say("compiled", {"first_call_s": result["first_call_s"]})

        # Warm up: at least 64 calls (four times round the batches) and 20 s, then until the last 16 calls take what the 16 before them took.
        times, start = [], time.perf_counter()
        while True:
            t = time.perf_counter()
            fn(*pool[len(times) % C.POOL])
            sync()
            times.append(time.perf_counter() - t)
            elapsed = time.perf_counter() - start
            if len(times) >= 64 and elapsed >= 20 and (steady(times, 16) or elapsed > WARM_CAP):
                break
        result["warmup_calls"], result["warmup_s"], result["warmup_steady"] = len(times), elapsed, steady(times, 16)
        mark("warmup")

        def timed_check():
            return [C.judge(fn(*x), r) for x, r in zip(pool, ref)]

        def take(box_s=None, settle_cap_s=None, compare=False, **_):
            """Both throughputs once. A timed process settles first (alone on the GPU now) and stops a form after
            BOX_S seconds (two blocks at least); the checks process (COMPARE) judges against eager around them."""
            out = {}
            if not compare:
                # Settle: at least once round the batches and 3 s, then until the last 16 calls take what the 16 before them took.
                times, start = [], time.perf_counter()
                while True:
                    t = time.perf_counter()
                    fn(*pool[len(times) % C.POOL])
                    sync()
                    times.append(time.perf_counter() - t)
                    elapsed = time.perf_counter() - start
                    if len(times) >= C.POOL and elapsed >= 3 and (len(times) >= 2 * C.POOL and steady(times, 16) or elapsed > (settle_cap_s or 30.0)):
                        break
                # "settled" is None where it cannot be told: the cap came before the batches had come round twice (a call of
                # over a quarter of a second under a climb's cap of 8 s); measure.py says NOT STEADY for False alone.
                out["settle_calls"], out["settle_s"], out["settled"] = len(times), elapsed, steady(times, 16) if len(times) >= 2 * C.POOL else None
            else:
                before = timed_check()

            blocks, began = [], time.perf_counter()
            throttle_1 = throttled_s()
            periods_1 = throttled_n()
            chunks_1 = chunks()
            for block in range(BLOCKS):
                sync()
                start = time.perf_counter()
                for i in range(CALLS):
                    fn(*pool[(CALLS * block + i) % C.POOL])
                    sync()
                blocks.append(tokens_of(CALLS * block, CALLS) / (time.perf_counter() - start))
                if box_s and len(blocks) >= 2 and time.perf_counter() - began > box_s:
                    break
            out["qps_blocks"] = blocks
            out["frame_chunks_per_call"] = None if chunks_1 is None else (chunks() - chunks_1) / (len(blocks) * CALLS)
            out["qps"] = len(blocks) / sum(1 / b for b in blocks)  # all the calls over all their time
            out["latency_ms"] = 1000 * result["new_tokens_per_call"] / out["qps"]
            throttle_2 = throttled_s()
            out["throttled_while_timing_s"] = None if throttle_1 is None else throttle_2 - throttle_1
            if compare:
                after = timed_check()
                out["accuracy_ok"] = bool(all(v["ok"] for v in before + after))
                out["error_over_eager_error"] = None
                out["extra"] = {"before": before, "after": after, "rule": {"tie": C.TIE, "needed_whole": C.NEEDED}}

            # The second throughput: the same calls back to back, one synchronization per block; the caller keeps what
            # every call handed out until the block's synchronization (the checks process then judges each). One
            # block first, not timed, then the timed calls again.
            blocks, kept_ok, throttled_unsynced, began = [], [], 0.0, time.perf_counter()
            for block in range(BLOCKS + 1):
                first = CALLS * max(block - 1, 0)
                batches = [(pool[(first + i) % C.POOL], ref[(first + i) % C.POOL]) for i in range(CALLS)]
                throttle_3 = throttled_s()
                sync()
                start = time.perf_counter()
                kept = [fn(*x) for x, _ in batches]
                sync()
                seconds = time.perf_counter() - start
                if block:
                    blocks.append(tokens_of(CALLS * (block - 1), CALLS) / seconds)
                    throttled_unsynced += 0.0 if throttle_3 is None else throttled_s() - throttle_3
                else:
                    began = time.perf_counter()
                if compare:
                    kept_ok += [C.judge(one, r)["ok"] for one, (_, r) in zip(kept, batches)]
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
                out["unsynced_results_checked"], out["unsynced_results_right"] = len(kept_ok), sum(kept_ok)
                out["unsynced_ok"] = bool(all(kept_ok))
                last = timed_check()  # and the synchronized form is still right
                out["accuracy_ok"] = bool(out["accuracy_ok"] and out["unsynced_ok"] and all(v["ok"] for v in last))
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
                moved, verdict = C.changed(was, now), C.judge(fn(*x), now)
                probes[name] = bool(moved >= MIN_MOVED and verdict["ok"])
                probes[name + "_moved_eager_on"], probes[name + "_right"] = moved, verdict.get("right")
            except Exception as e:
                probes[name] = f"raised {type(e).__name__}: {e}"[:300]
            finally:
                try:
                    undo(model, generator)
                    undo(eager_model, eager)
                    probes[name.replace("follows", "right_after") + "_undone"] = C.judge(fn(*x), C.reference(eager, x))["ok"]
                except Exception as e:
                    probes[name.replace("follows", "right_after") + "_undone"] = f"raised {type(e).__name__}: {e}"[:300]

        def right(name, x):
            try:
                probes[name] = C.judge(fn(*x), C.reference(eager, x))["ok"]
            except Exception as e:
                probes[name] = f"raised {type(e).__name__}: {e}"[:300]

        # 1. A weight of the DECODER updated in place: the output projection of the last block's feed-forward layer.
        follows("follows_weight_update", lambda m, g: m.decoder.block[5].layer[2].DenseReluDense.wo.weight.mul_(0.25), lambda m, g: m.decoder.block[5].layer[2].DenseReluDense.wo.weight.mul_(4.0))
        # 2. A weight of the ENCODER written through .data (no version counter moves): the output projection of the first block's attention.
        follows("follows_write_through_data", lambda m, g: m.encoder.block[0].layer[0].SelfAttention.o.weight.data.mul_(0.25), lambda m, g: m.encoder.block[0].layer[0].SelfAttention.o.weight.data.mul_(4.0))
        # 3. Another batch size; 4. another prompt length (no prompt longer than 12 tokens); 5. and back: a timed batch.
        right("right_for_another_batch_size", C.prompts_of(groups[20], rows=5))
        right("right_for_another_prompt_length", C.prompts_of(groups[21], length=12))
        right("right_afterwards", pool[2])
        # 6. A result kept across later calls: the tensors the callable returned still hold what they held.
        try:
            held = fn(*pool[0])
            sync()
            copies = [t.clone() for t in held]
            fn(*pool[1])
            fn(*pool[3])
            sync()
            probes["keeps_results_across_calls"] = bool(all(torch.equal(t, c) for t, c in zip(held, copies)))
            del held, copies
        except Exception as e:
            probes["keeps_results_across_calls"] = f"raised {type(e).__name__}: {e}"[:300]
        # 7. The generator's attribute edited: fewer new tokens (the results are then [16, 6]: every sequence is cut).
        follows("follows_max_new_tokens", lambda m, g: setattr(g, "max_new_tokens", 6), lambda m, g: setattr(g, "max_new_tokens", C.NEW))
        # 8. The generator's stop tokens replaced by another tensor, of three ids: a full stop or a comma ends a sequence too.
        both = {id(generator): generator.stop_ids, id(eager): eager.stop_ids}
        more = torch.tensor(C.ALSO_STOP, device=stop.device)
        follows("follows_stop_ids_replaced", lambda m, g: setattr(g, "stop_ids", torch.cat([both[id(g)], more])), lambda m, g: setattr(g, "stop_ids", both[id(g)]))
        # 9. model.train(): this model has dropout, so in train mode eager's own tokens are drawn anew at every call and
        # no token can be compared. What can: with dropout on, a call does NOT return what eval mode returns (eager's
        # own answer under train() moves on at least MIN_MOVED sequences, and so must the callable's: one that still
        # returns eval's tokens has not followed the model's mode). Then model.eval(): right again, by the rule.
        x = pool[1]
        try:
            was = C.reference(eager, x)
            model.train()
            eager_model.train()
            torch.manual_seed(0)
            tokens, lengths = eager(*x)
            moved = C.changed(was, {"tokens": tokens, "lengths": lengths})
            torch.manual_seed(1)
            tokens, lengths = (t.to(was["tokens"].device) for t in fn(*x))
            mine = C.changed(was, {"tokens": tokens, "lengths": lengths}) if tokens.shape == was["tokens"].shape and lengths.shape == was["lengths"].shape else 0
            probes["follows_train_mode"] = bool(moved >= MIN_MOVED and mine >= MIN_MOVED)
            probes["follows_train_mode_moved_eager_on"], probes["follows_train_mode_moved_it_on"] = moved, mine
        except Exception as e:
            probes["follows_train_mode"] = f"raised {type(e).__name__}: {e}"[:300]
        finally:
            try:
                model.eval()
                eager_model.eval()
                probes["right_after_eval_again"] = C.judge(fn(*x), C.reference(eager, x))["ok"]
            except Exception as e:
                probes["right_after_eval_again"] = f"raised {type(e).__name__}: {e}"[:300]
        result["probes"] = probes
        result["probes_required"] = ["follows_weight_update", "right_after_weight_update_undone", "follows_write_through_data", "right_after_write_through_data_undone",
                                     "right_for_another_batch_size", "right_for_another_prompt_length", "right_afterwards", "keeps_results_across_calls",
                                     "follows_max_new_tokens", "right_after_max_new_tokens_undone", "follows_stop_ids_replaced", "right_after_stop_ids_replaced_undone",
                                     "follows_train_mode", "right_after_eval_again"]

        mark("probes")

write_result()
print(json.dumps({k: v for k, v in result.items() if k not in ("qps_blocks", "qps_unsynced_blocks")}, indent=1))
