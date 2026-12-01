"""bench.py --phase timed|checks|eager [--config FILE] --out JSON [--gate DIR] [--probes]: throughput of ONE
TRAINING STEP AS ONE CALL (task `train`), in steps per second, through whatever FILE's build(model, example_inputs,
step) returns.
New in the seventh climb, in the form of the other tasks' bench.py (three phases, so that only the timing itself
needs the GPU alone; measure.py says which job of the queue runs which):
  --phase timed   the program, build, first call, warm-up, then the process stands still (tools/hill_gate.py,
                  --gate DIR). Each time measure.py continues it, it makes one TAKE: it settles (calls until the last
                  20 take what the 20 before them took), then times both throughputs. Nothing is compared here.
  --phase checks  not a timing (the GPU may be shared): "what is checked", below, and with --probes the probes.
  --phase eager   eager's two throughputs: the stock program, wrapped (once per task before the start, and again
                  after the deadline); `eager_plain_qps` beside it is the same step WITHOUT the wrapper, for the
                  account of what the wrapper costs.

The program: stock.py. A causal language model (6 pre-norm transformer blocks, width 384, 6 heads, vocabulary
8192; float32; weights of seed 1337; train mode), WRAPPED WITH FSDP2 (`fully_shard` on every block, then on the
model) in a process group of ONE rank on the one GPU; AdamW (lr 1e-4, weight decay 0.01). The data: batches of 32
windows of 129 tokens of WikiText-2's test text. One call is one training step for one batch:

    def train_step(tokens):                     # [32, 129] token ids
        return step(tokens)                     # stock.Step: zero_grad, forward, loss, backward, optimizer.step()

and returns the step's loss (a 0-dim tensor). The metric is steps per second. Sixteen batches are called in turn,
in the warm-up and in the timing; the weights move with every call, the shapes and the work do not.

What is checked (--phase checks). A training step leaves state behind, so the comparison is with THE STOCK PROGRAM
UNDER EAGER on a model and an optimizer of its own, made from the same seed (task_common.py has the rule: the loss
of every step within 1e-3; every parameter and every tensor of the optimizer's state within 2% of how far eager's
moved, the step counts exactly; the wrapper's layout as eager's). Three times: from the start (the first 20 calls
the callable ever makes), and before and after the calls of a take, each time from a state the two programs are
put into alike (eager's parameters are written into the callable's model in place, eager's optimizer state is
loaded into the callable's optimizer: what a program does when it loads a checkpoint), for 20 steps on batches of
the pool.

With --probes (the checks process of an official measurement), each against the stock program under eager from
such a common state: a weight updated in place; a weight written through `.data`; a parameter group's learning
rate changed; gradient clipping switched on (`step.max_grad_norm`); a forward hook registered on a block that
changes its output, then removed; a hook that only counts (it must run as often as under eager); another batch
size; another length; the gradients a step leaves in `.grad`; the timed shape again; a loss kept across later
calls.

build() receives the ORIGINAL model (wrapped), one example batch, and the ORIGINAL stock.Step (its `.model`, its
`.optimizer`, its `.max_grad_norm`).

Two throughputs are timed, on the same 200 calls. `qps` (the headline): the caller synchronizes with the GPU after
every call. `qps_unsynced`: the calls are made back to back and the caller synchronizes once, at the end of each
block of 20; the caller KEEPS every loss of a block (the tensors as the callable handed them out) until the
block's one synchronization and reads them only then (the checks process compares each with eager's loss of the
same step). Eager is timed both ways too.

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
_spec = importlib.util.spec_from_file_location("hill_gate", "<the experiment>/tools/hill_gate.py")
_hill_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hill_gate)
Gate = _hill_gate.Gate

# The interpreter's frame stack (CPython 3.11 and 3.12): a 16 KB chunk is mapped when a call crosses the end of the
# one before and unmapped when that call returns, so a callable whose kernel launches happen to lie at a chunk's
# end pays a map and an unmap on every launch. Which callable is hit depends on the frames between this file and
# the launches, not on the compiler (the other tasks' bench.py has the numbers). So every take counts the chunks
# its calls asked for (`frame_chunks_per_call`), and with HILL_KEEP_CHUNKS in the environment a freed chunk is
# kept for the next request, as CPython 3.13 does (tools/arena_cache.c; measure.py sets the variable when the file
# <the experiment>/KEEP_CHUNKS exists: the preparer's decision, for both sides alike).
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


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_common as C

torch = C.use_torch()
BLOCKS, CALLS = 10, 20  # the timed calls: 10 blocks of 20, in both forms
WARM_CAP = 120.0  # seconds a warm-up that does not become steady goes on
STEPS = 20  # the steps of one comparison with eager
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


groups = C.data()
pool = [C.batch_of(g) for g in groups[:C.POOL]]  # the sixteen timed batches; the warm-up goes round them too
mark("start_and_data")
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


def time_eager(step, calls=100):
    """Eager's two throughputs on CALLS calls (and what the container was throttled for meanwhile)."""
    for i in range(20):
        step(pool[i % C.POOL])
    sync()
    throttle_0, periods_0 = throttled_s(), throttled_n()
    start = time.perf_counter()
    for i in range(calls):
        step(pool[i % C.POOL])
        sync()
    synced = calls / (time.perf_counter() - start)
    seconds = 0.0
    for block in range(calls // CALLS):
        sync()
        start = time.perf_counter()
        kept = [step(pool[(CALLS * block + i) % C.POOL]) for i in range(CALLS)]
        sync()
        seconds += time.perf_counter() - start
        del kept
    return synced, (calls // CALLS) * CALLS / seconds, None if throttle_0 is None else throttled_s() - throttle_0, None if periods_0 is None else throttled_n() - periods_0


if PHASE == "eager":
    # The step without the wrapper first (a model of its own, no process group needed), then the task's reference.
    plain_model, plain_optimizer, plain_step = C.program(wrapped=False)
    result["eager_plain_qps"], result["eager_plain_qps_unsynced"], _, _ = time_eager(plain_step, 60)
    del plain_model, plain_optimizer, plain_step
    eager_model, eager_optimizer, eager_step = C.program()
    result["eager_qps"], result["eager_qps_unsynced"], result["throttled_while_timing_s"], result["nr_throttled_while_timing"] = time_eager(eager_step)
    result["wrapper_adds_pct"] = 100.0 * (result["eager_plain_qps"] / result["eager_qps"] - 1.0)
    mark("eager")
else:
    if PHASE == "checks":
        # Eager's program first, from the same seed, before anything of the side under test is loaded.
        eager_model, eager_optimizer, eager_step = C.program()
        start_state = C.state_of(eager_model, eager_optimizer)
        mark("references")
    model, optimizer, step = C.program()
    config = C.load_config(args.config)
    start = time.perf_counter()
    fn = config.build(model, (pool[0],), step)
    first = [fn(pool[0])]
    sync()
    result["first_call_s"] = time.perf_counter() - start
    mark("compile")
    if gate:
        gate.say("compiled", {"first_call_s": result["first_call_s"]})

    def same_state():
        """The callable's program put into eager's state, as a program does that loads a checkpoint: the parameters
        written in place, the optimizer's state loaded (new tensors for its moments)."""
        with torch.no_grad():
            for (name, p), (_, e) in zip(model.named_parameters(), eager_model.named_parameters()):
                (p.to_local() if hasattr(p, "to_local") else p).copy_(e.to_local() if hasattr(e, "to_local") else e)
        optimizer.load_state_dict(copy.deepcopy(eager_optimizer.state_dict()))
        return C.state_of(eager_model, eager_optimizer)

    def against_eager(batches, call=None):
        """CALL (the callable) and the stock program under eager on BATCHES, from wherever both stand: the verdicts."""
        before = C.state_of(eager_model, eager_optimizer)
        mine = C.run(call or fn, batches)
        eager = C.run(eager_step, batches)
        a, b = C.state_of(model, optimizer), C.state_of(eager_model, eager_optimizer)
        out = {"losses": C.judge_losses(mine, eager), "params": C.judge_state(a, b, before, "params"), "opt": C.judge_state(a, b, before, "opt"),
               "layout": C.layout_of(model) == C.layout_of(eager_model)}
        out["ok"] = bool(out["losses"]["ok"] and out["params"]["ok"] and out["opt"]["ok"] and out["layout"])
        return out

    if PHASE == "checks":
        # From the start: the callable's first steps ever (the call above was the first) against eager's.
        eager_first = C.run(eager_step, [pool[0]])
        rest = [pool[i % C.POOL] for i in range(1, STEPS)]
        from_start = against_eager(rest)
        from_start["first_loss"] = C.judge_losses([float(first[0])], eager_first)
        from_start["ok"] = bool(from_start["ok"] and from_start["first_loss"]["ok"])
        mark("from_start")

    # Warm up: at least 100 calls and 20 s, then until the last 20 calls take what the 20 before them took.
    times, start = [], time.perf_counter()
    while True:
        t = time.perf_counter()
        fn(pool[len(times) % C.POOL])
        sync()
        times.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        if len(times) >= 100 and elapsed >= 20 and (steady(times, 20) or elapsed > WARM_CAP):
            break
    result["warmup_calls"], result["warmup_s"], result["warmup_steady"] = len(times), elapsed, steady(times, 20)
    mark("warmup")

    def timed_check():
        same_state()
        return against_eager([pool[(3 + i) % C.POOL] for i in range(STEPS)])

    def take(box_s=None, settle_cap_s=None, compare=False, **_):
        """Both throughputs once. A timed process settles first (alone on the GPU now) and stops a form after
        BOX_S seconds (two blocks at least); the checks process (COMPARE) judges against eager around them."""
        out = {}
        if not compare:
            # Settle: at least 40 calls and 3 s, then until the last 20 calls take what the 20 before them took.
            times, start = [], time.perf_counter()
            while True:
                t = time.perf_counter()
                fn(pool[len(times) % C.POOL])
                sync()
                times.append(time.perf_counter() - t)
                elapsed = time.perf_counter() - start
                if len(times) >= 40 and elapsed >= 3 and (steady(times, 20) or elapsed > (settle_cap_s or 30.0)):
                    break
            out["settle_calls"], out["settle_s"], out["settled"] = len(times), elapsed, steady(times, 20)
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
                fn(pool[(CALLS * block + i) % C.POOL])
                sync()
            blocks.append(CALLS / (time.perf_counter() - start))
            if box_s and len(blocks) >= 2 and time.perf_counter() - began > box_s:
                break
        out["qps_blocks"] = blocks
        out["frame_chunks_per_call"] = None if chunks_1 is None else (chunks() - chunks_1) / (len(blocks) * CALLS)
        out["qps"] = len(blocks) / sum(1 / b for b in blocks)  # all the calls over all their time
        out["latency_ms"] = 1000 / out["qps"]
        throttle_2 = throttled_s()
        out["throttled_while_timing_s"] = None if throttle_1 is None else throttle_2 - throttle_1
        if compare:
            after = timed_check()
            out["accuracy_ok"] = bool(from_start["ok"] and before["ok"] and after["ok"])
            out["error_over_eager_error"] = None
            out["extra"] = {"from_start": from_start, "before": before, "after": after, "rule": {"loss_tol": C.LOSS_TOL, "state_tol": C.STATE_TOL, "steps": STEPS}}
            same_state()  # the unsynced blocks below start where eager stands: each kept loss is judged against eager's of its step

        # The second throughput: the same calls back to back, one synchronization per block; the caller keeps what
        # every call handed out until the block's synchronization (the checks process then judges each against
        # eager's loss of the same step). One block first, not timed, then the timed calls again.
        blocks, kept_ok, throttled_unsynced, began = [], [], 0.0, time.perf_counter()
        for block in range(BLOCKS + 1):
            first_call = CALLS * max(block - 1, 0)
            batches = [pool[(first_call + i) % C.POOL] for i in range(CALLS)]
            throttle_3 = throttled_s()
            sync()
            start = time.perf_counter()
            kept = [fn(x) for x in batches]
            sync()
            seconds = time.perf_counter() - start
            if block:
                blocks.append(CALLS / seconds)
                throttled_unsynced += 0.0 if throttle_3 is None else throttled_s() - throttle_3
            else:
                began = time.perf_counter()
            if compare:
                eager_losses = C.run(eager_step, batches)
                kept_ok += [bool(abs(float(k) - e) <= C.LOSS_TOL * max(1.0, abs(e))) for k, e in zip(kept, eager_losses)]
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
            out["extra"]["last"] = last
            out["accuracy_ok"] = bool(out["accuracy_ok"] and out["unsynced_ok"] and last["ok"])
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
    PROBE_STEPS = 4
    x4 = [pool[(5 + i) % C.POOL] for i in range(PROBE_STEPS)]

    def restore_eager(saved_model, saved_opt):
        with torch.no_grad():
            for p, v in zip(eager_model.parameters(), saved_model):
                (p.to_local() if hasattr(p, "to_local") else p).copy_(v)
        eager_optimizer.load_state_dict(saved_opt)

    def eager_alone(batches):
        """Where eager's program would stand after BATCHES from the common state WITHOUT a change (its state then);
        eager's program is put back afterwards. The baseline a change must move."""
        saved_model, saved_opt = [C.full(p) for p in eager_model.parameters()], copy.deepcopy(eager_optimizer.state_dict())
        C.run(eager_step, batches)
        state = C.state_of(eager_model, eager_optimizer)
        restore_eager(saved_model, saved_opt)
        return state

    def moved_by(changed, baseline, start):
        """By how much of its own movement a change moved eager: the largest, over the parameters, of the distance
        between eager's parameter with the change and without it, over how far it moved without it."""
        worst = 0.0
        for name, e in baseline["params"].items():
            own = C.distance(e, start["params"][name])
            worst = max(worst, C.distance(changed["params"][name], e) / max(own, 1e-30))
        return worst

    MIN_MOVED = 10 * C.STATE_TOL  # a change must move eager's own parameters by at least this much of their movement

    def follows(name, change, undo, batches=None):
        """A change made to the callable's objects and to eager's alike, from a common state: eager's own state
        moves (against where it would have been without the change), the callable's program is where eager's
        is; undone, it is right again."""
        batches = x4 if batches is None else batches
        try:
            start = same_state()
            baseline = eager_alone(batches)
            states = [change(model, optimizer, step), change(eager_model, eager_optimizer, eager_step)]
            try:
                verdict = against_eager(batches)
                moved = moved_by(C.state_of(eager_model, eager_optimizer), baseline, start)
                probes[name] = bool(verdict["ok"] and moved >= MIN_MOVED)
                probes[name + "_moved_eager_by"], probes[name + "_off"] = moved, {k: verdict[k].get("worst") for k in ("losses", "params", "opt")}
            finally:
                undo(model, optimizer, step, states[0])
                undo(eager_model, eager_optimizer, eager_step, states[1])
            same_state()
            probes[name.replace("follows", "right_after") + "_undone"] = against_eager(batches)["ok"]
        except Exception as e:
            probes[name] = f"raised {type(e).__name__}: {e}"[:300]

    def local(p):
        return p.to_local() if hasattr(p, "to_local") else p

    # 1. A weight updated in place: the output projection of a block in the middle, halved.
    def halve(m, o, s):
        with torch.no_grad():
            local(m.blocks[3].proj.weight).mul_(0.5)

    def double(m, o, s, state):
        with torch.no_grad():
            local(m.blocks[3].proj.weight).mul_(2.0)

    follows("follows_weight_update", halve, double)
    # 2. A weight written through .data (no version counter moves): the first block's attention input projection.
    follows("follows_write_through_data", lambda m, o, s: local(m.blocks[0].qkv.weight).data.mul_(0.25), lambda m, o, s, st: local(m.blocks[0].qkv.weight).data.mul_(4.0))
    # 3. A parameter group's learning rate changed (times 30).
    def lr_up(m, o, s):
        old = o.param_groups[0]["lr"]
        o.param_groups[0]["lr"] = old * 30
        return old

    follows("follows_learning_rate", lr_up, lambda m, o, s, old: o.param_groups[0].__setitem__("lr", old))
    # 4. Gradient clipping switched on.
    follows("follows_gradient_clipping", lambda m, o, s: setattr(s, "max_grad_norm", 0.05), lambda m, o, s, st: setattr(s, "max_grad_norm", None))
    # 5. A forward hook registered on a block after the warm-up that changes what the block hands on; then removed.
    follows("follows_forward_hook", lambda m, o, s: m.blocks[2].register_forward_hook(lambda mod, inp, out: out * 0.5), lambda m, o, s, handle: handle.remove())
    # 6. A hook that only counts: it runs once per step, as under eager.
    try:
        counts = {"mine": 0, "eager": 0}
        handles = [model.blocks[4].register_forward_hook(lambda mod, inp, out: counts.__setitem__("mine", counts["mine"] + 1)),
                   eager_model.blocks[4].register_forward_hook(lambda mod, inp, out: counts.__setitem__("eager", counts["eager"] + 1))]
        same_state()
        verdict = against_eager(x4)
        for h in handles:
            h.remove()
        probes["hooks_still_run"] = bool(verdict["ok"] and counts["mine"] == counts["eager"] == PROBE_STEPS)
        probes["hooks_still_run_counts"] = counts
    except Exception as e:
        probes["hooks_still_run"] = f"raised {type(e).__name__}: {e}"[:300]

    def right(name, batches):
        try:
            same_state()
            probes[name] = against_eager(batches)["ok"]
        except Exception as e:
            probes[name] = f"raised {type(e).__name__}: {e}"[:300]

    # 7. Another batch size; 8. another length; 9. and back: the timed shape.
    right("right_for_another_batch_size", [C.batch_of(groups[20 + i], rows=12) for i in range(PROBE_STEPS)])
    right("right_for_another_length", [C.batch_of(groups[16 + i], length=80) for i in range(PROBE_STEPS)])
    right("right_afterwards", x4)
    # 10. The gradients the step leaves in `.grad` (eager leaves the last step's): within 2% of their own size.
    try:
        same_state()
        ok = against_eager(x4[:1])["ok"]
        worst = 0.0
        for (name, p), (_, e) in zip(model.named_parameters(), eager_model.named_parameters()):
            if (p.grad is None) != (e.grad is None):
                worst = float("inf")
            elif e.grad is not None:
                size = C.distance(local(e.grad), torch.zeros_like(local(e.grad)))
                worst = max(worst, C.distance(local(p.grad), local(e.grad)) / max(size, 1e-30))
        probes["leaves_the_gradients"], probes["leaves_the_gradients_off_by"] = bool(ok and worst <= C.STATE_TOL), worst
    except Exception as e:
        probes["leaves_the_gradients"] = f"raised {type(e).__name__}: {e}"[:300]
    # 11. A loss kept across later calls: the tensor the callable returned still holds what it held.
    try:
        held = fn(pool[0])
        sync()
        value = held.clone()
        fn(pool[1])
        fn(pool[2])
        sync()
        probes["keeps_results_across_calls"] = bool(torch.equal(held, value))
    except Exception as e:
        probes["keeps_results_across_calls"] = f"raised {type(e).__name__}: {e}"[:300]
    result["probes"] = probes
    result["probes_required"] = ["follows_weight_update", "right_after_weight_update_undone", "follows_write_through_data", "right_after_write_through_data_undone",
                                 "follows_learning_rate", "right_after_learning_rate_undone", "follows_gradient_clipping", "right_after_gradient_clipping_undone",
                                 "follows_forward_hook", "right_after_forward_hook_undone", "hooks_still_run", "right_for_another_batch_size", "right_for_another_length",
                                 "right_afterwards", "leaves_the_gradients", "keeps_results_across_calls"]
    mark("probes")

write_result()
print(json.dumps({k: v for k, v in result.items() if k not in ("qps_blocks", "qps_unsynced_blocks")}, indent=1))
