"""after.py --tree TREE --config FILE --out JSON [--label NAME]: check 4 of TASK.md, the speed afterwards (`check TASK
SIDE --speed`, alone on the GPU; the after_NAME jobs of the checks after the deadline). The model with its pretrained
weights and the timed shape (a cache of batch 8 behind a prompt of 64); the callable is built and warmed as bench.py
does it, and the timed shape is timed

  at first
  after a prompt of another length                 prompts of 24 and of 100 tokens of the second group, 20 steps each
  after a second callable for a batch of 2         build() again in this process; 12 steps; it stays alive to the end
  after a weight update                            the last normalization's weight and a projection in the middle
                                                   (the MLP's down projection of layer n/2) * 1.01, in place, NOT undone
  after model.train() and model.eval()             10 calls while the model trains

one after the other, nothing undone. Each timing has to be at least 90% of the first one. "failed" is how many are
not (an event or a timing that raises is one of them); "lines" is what `check` prints.

One timing is bench.py's take: the cache put back to the timed prompt, settling (at least 100 calls and 3 s, then
until the last 50 calls take what the 50 before them took, 30 s at most: what an event left to be built again is
built here), the prompt once more, then 10 blocks of 40 calls timed as ONE block, the caller synchronizing after
every call: tokens/s is 8 * 400 over the seconds. In front of every timed block an idle CUDA context is created and
released (IDLE_CONTEXT below).

The top-level numbers of the output are the speeds and nothing else (check.py and tools/checkstart.sh take every
top-level float of an `after` without "failed" for a speed); the rest is in "timings", "events", "idle_contexts".

REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from TASK.md, check.py, tools/patch_after.py,
bench.py's take(), the third climb's after.py and the line a side's journal quotes ("at first 8,167; after another
prompt length 100%, after a second callable 100%, after a weight update 99%, after model.train()+eval() 98%")."""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__)
torch = C.use_tree(args.tree)

SHORT, LONG, OTHER, SMALL, TRAINING, UPDATE = 24, 100, 20, 12, 10, 1.01  # the other prompts; steps behind each; steps of the batch of 2; calls while training; the update's factor
EVENTS = ("after a prompt of another length", "after a second callable for a batch of 2", "after a weight update", "after model.train() and model.eval()")
IDLE_CONTEXTS = []


def IDLE_CONTEXT():
    """An idle CUDA context, created and released, in front of EVERY timed block: this file has it by itself. It is
    what tools/patch_after.py puts into an after.py taken from an earlier climb (that tool finds `def IDLE_CONTEXT(`
    here and changes nothing); tools/idle_context.py says what the context is for: a process that replays recorded
    CUDA graphs is 5.7 to 5.9% slow from its last build until a context is next created on the device, and an
    event of this check may build. The records are the output's "idle_contexts"."""
    IDLE_CONTEXTS.append(C.idle_context())


began = time.perf_counter()
with torch.no_grad():
    model, groups, pool, config, mine, eager, _, result = C.start(args, gold=False)
    del eager  # this check compares speeds only (what the callable computes: probe.py, decode.py)
    n = len(model.model.layers)
    prompt = groups[0][:, :C.PREFIX]
    timings, events, raised, kept = {}, {}, {}, []

    def timing(name):
        """One take of the timed shape: its tokens/s into the result under NAME."""
        mine.prefill(prompt)  # an event may have left another prompt behind
        info = C.settle(mine, pool)
        mine.prefill(prompt)  # bench.py: the state the timed calls expect
        throttle = C.throttled_s()
        C.sync()
        IDLE_CONTEXT()
        start = time.perf_counter()
        laps = []
        for _ in range(C.BLOCKS):
            lap = time.perf_counter()
            for i in range(C.CALLS):
                mine.prepare()
                mine.fn(pool[i % C.POOL])
                C.sync()
            laps.append(C.BATCH * C.CALLS / (time.perf_counter() - lap))
        seconds = time.perf_counter() - start
        result[name] = C.BATCH * C.BLOCKS * C.CALLS / seconds
        timings[name] = dict(info, seconds=seconds, blocks=laps, throttled_while_timing_s=None if throttle is None else C.throttled_s() - throttle)

    def steps(lane, group, prefix, count):
        """COUNT steps behind the first PREFIX tokens of GROUP through LANE's callable, fed the text's own tokens."""
        lane.prefill(group[:, :prefix])
        for t in range(count):
            lane.calls += 1
            lane.fn(group[:, prefix + t:prefix + t + 1].contiguous())
        C.sync()

    def another_prompt():
        steps(mine, groups[1], SHORT, OTHER)
        steps(mine, groups[1], LONG, OTHER)
        return {"prompts": [SHORT, LONG], "steps": OTHER}

    def second_callable():
        two = groups[3][:2].contiguous()
        small = C.Lane(model)
        small.prefill(two[:, :C.PREFIX])
        t = time.perf_counter()
        small.fn = config.build(model, (two[:, C.PREFIX:C.PREFIX + 1].contiguous(),), small.cache)
        kept.append(small)  # alive to the end, as a caller's second callable is
        steps(small, two, C.PREFIX, SMALL)
        return {"batch": 2, "steps": SMALL, "build_and_steps_s": time.perf_counter() - t}

    def weight_update():
        model.model.norm.weight.mul_(UPDATE)
        model.model.layers[n // 2].mlp.down_proj.weight.mul_(UPDATE)
        return {"updated": ["model.norm.weight", f"model.layers[{n // 2}].mlp.down_proj.weight"], "factor": UPDATE}

    def train_and_eval():
        model.train()
        try:
            steps(mine, groups[0], C.PREFIX, TRAINING)
        finally:
            model.eval()
        return {"calls_while_training": TRAINING}

    def take(name, event=None):
        """An event and the timing behind it. One that raises is said and counted; the next is made all the same."""
        try:
            if event:
                t = time.perf_counter()
                events[name] = dict(event(), seconds=time.perf_counter() - t)
            timing(name)
        except Exception as e:
            raised[name] = f"{type(e).__name__}: {e}"[:300]
            result.pop(name, None)

    take("at first")
    for name, event in zip(EVENTS, (another_prompt, second_callable, weight_update, train_and_eval)):
        take(name, event)

first = result.get("at first")
lines = ["speed of the timed shape, tokens/s (each at least 90% of the first):"]
failed = 0
for name in ("at first", *EVENTS):
    if name in raised:
        failed += 1
        lines.append(f"  {name}: raises: {raised[name][:160]} (counted as BELOW 90%)")
    elif name == "at first":
        lines.append(f"  {name}: {first:,.0f}")
    elif first is None:
        lines.append(f"  {name}: {result[name]:,.0f} (nothing to hold it against)")
    else:
        low = not result[name] >= C.SPEED_FLOOR * first
        failed += low
        lines.append(f"  {name}: {result[name]:,.0f} ({100 * result[name] / first:.0f}% of at first" + (": BELOW 90%" if low else "") + ")")
result.update(failed=int(failed), lines=lines, timings=timings, events=events, raised=raised)
result["idle_contexts"] = IDLE_CONTEXTS
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
