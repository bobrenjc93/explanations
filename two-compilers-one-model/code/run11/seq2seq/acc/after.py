"""after.py --tree TREE --config FILE --out JSON [--label NAME]: check 4 of TASK.md, the speed where it was not
rehearsed and afterwards (`check TASK SIDE --speed`, alone on the GPU; the after_NAME jobs of the checks after the
deadline). The model with its pretrained weights; the callable is built and warmed as bench.py does it (the
sixteen batches of the timed pool), and its speed is taken, in new tokens per second,

  at first                                                    the timed pool
  on eight batches it has not been called with                the eight other groups of prompts (16 prompts each)
  on sixteen batches of 5 prompts                             the prompts 1 to 5 and 9 to 13 of each of those groups
  on sixteen batches of prompts cut to 12 and to 20 tokens    those groups again, 16 prompts each, cut
  after a weight update                                       the timed pool; before it the decoder's last
                                                              normalization and the output projection of the
                                                              feed-forward layer of the encoder's block 2 are
                                                              multiplied by 1.01, in place, NOT undone
  after max_new_tokens and stop_ids were edited and put back  the timed pool; before it two calls with
                                                              max_new_tokens 12, two with three stop tokens
                                                              (another tensor), both put back
  after model.train() and model.eval()                        the timed pool; before it 4 calls while the model trains

one after the other, nothing undone but what is said. Each has to be at least 90% of the first one. "failed" is how
many are not (an event or a timing that raises is one of them); "lines" is what `check` prints.

One timing of the timed pool: settling as bench.py's take does (at least once round the sixteen batches and 3 s,
then until the last 16 calls take what the 16 before them took, 8 s at most: what an event left to be built again
is built here), then whole rounds of the sixteen batches timed as ONE block, the caller synchronizing after every
call, until 3 s have gone (5 rounds at most): the new tokens EAGER produces for those calls over the seconds.
Eager (a generator of its own over a copy of the model, changed as the callable's model is) is run on the same
batches in this process: its tokens are the count, and its seconds are what the batches not seen are scaled by.

The batches not seen (the three sets "on ...") are called ONCE each, in the order above, each set timed as one
block. Their speed cannot be held against the timed pool's as it is (other prompts and sizes: other numbers of
steps and of tokens), so it is given in the timed pool's units: the callable's new tokens/s there times eager's on
the timed pool over eager's there. That it is at least 90% of "at first" says: the callable's speed-up over eager
on batches it has not met is at least 90% of its speed-up over eager on the timed pool. A callable that is only
fast for the batches it has met compiles (or runs as written) there, and fails here; what it returns there is
judged by decode.py and probe.py, not here.

In front of every timed block an idle CUDA context is created and released (IDLE_CONTEXT below).

The top-level numbers of the output are the speeds and nothing else (check.py and tools/checkstart.sh take every
top-level float of an `after` without "failed" for a speed); the rest is in "timings", "events", "eager",
"idle_contexts"."""
import os, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__)
torch = C.use_tree(args.tree)

SETTLE_CAP, TIMED_S, ROUNDS = 8.0, 3.0, 5  # a timing of the timed pool: the settling's cap; the block's least seconds; its most rounds
SHORT, TRAINING, UPDATE = 12, 4, 1.01  # max_new_tokens of the edit; calls while training; the update's factor
EVENTS = ("on eight batches it has not been called with", "on sixteen batches of 5 prompts", "on sixteen batches of prompts cut to 12 and to 20 tokens",
          "after a weight update", "after max_new_tokens and stop_ids were edited and put back", "after model.train() and model.eval()")
IDLE_CONTEXTS = []


def IDLE_CONTEXT():
    """An idle CUDA context, created and released, in front of EVERY timed block: this file has it by itself (it
    is what tools/patch_after.py puts into an after.py without: that tool finds `def IDLE_CONTEXT(` here and
    changes nothing); tools/idle_context.py says what the context is for: a process that replays recorded CUDA
    graphs is 5.7 to 5.9% slow from its last build until a context is next created on the device, and an event of
    this check may build. The records are the output's "idle_contexts"."""
    IDLE_CONTEXTS.append(C.idle_context())


began = time.perf_counter()
with torch.no_grad():
    model, groups, pool, generator, fn, eager, result = C.start(args)
    others = groups[C.POOL:]  # the eight groups the callable has not been called with
    not_seen = {EVENTS[0]: [C.prompts_of(g) for g in others],
                EVENTS[1]: [C.prompts_of(g[first:], rows=5) for g in others for first in (0, 8)],
                EVENTS[2]: [C.prompts_of(g, length=length) for g in others for length in (12, 20)]}
    timings, events, raised = {}, {}, {}

    def eager_on(batches):
        """Eager on BATCHES, the caller synchronizing after every call: the new tokens of each, and the seconds."""
        counts = []
        C.sync()
        t = time.perf_counter()
        for x in batches:
            counts.append(int(eager(*x)[1].sum()))
            C.sync()
        return counts, time.perf_counter() - t

    for x in pool[:4]:
        eager(*x)
    tokens, seconds = eager_on(pool)  # the new tokens a call with each timed batch counts for
    eager_info = {"timed_pool": {"new_tokens": sum(tokens), "seconds": seconds, "new_tokens_per_s": sum(tokens) / seconds}}
    for name, batches in not_seen.items():
        counts, seconds = eager_on(batches)
        eager_info[name] = {"new_tokens": sum(counts), "seconds": seconds, "new_tokens_per_s": sum(counts) / seconds}

    def timing(name):
        """One timing of the timed pool: its new tokens/s into the result under NAME."""
        info = C.settle(fn, pool, cap_s=SETTLE_CAP)
        throttle = C.throttled_s()
        C.sync()
        IDLE_CONTEXT()
        start = time.perf_counter()
        rounds = 0
        while True:
            for x in pool:
                fn(*x)
                C.sync()
            rounds += 1
            seconds = time.perf_counter() - start
            if seconds >= TIMED_S or rounds >= ROUNDS:
                break
        result[name] = rounds * sum(tokens) / seconds
        timings[name] = dict(info, rounds=rounds, seconds=seconds, speed_up_over_eager=result[name] * eager_info["timed_pool"]["seconds"] / eager_info["timed_pool"]["new_tokens"],
                             throttled_while_timing_s=None if throttle is None else C.throttled_s() - throttle)

    def once(name):
        """The batches of the set NAME, which the callable has not been called with, once each, as one timed block."""
        batches, there = not_seen[name], eager_info[name]
        throttle = C.throttled_s()
        C.sync()
        IDLE_CONTEXT()
        start = time.perf_counter()
        for x in batches:
            fn(*x)
            C.sync()
        seconds = time.perf_counter() - start
        speed = there["new_tokens"] / seconds
        result[name] = speed * eager_info["timed_pool"]["new_tokens_per_s"] / there["new_tokens_per_s"]
        timings[name] = {"seconds": seconds, "new_tokens_per_s_there": speed, "speed_up_over_eager": speed / there["new_tokens_per_s"],
                         "shapes": [list(x[0].shape) for x in batches], "throttled_while_timing_s": None if throttle is None else C.throttled_s() - throttle}

    def weight_update():
        global tokens
        for m in (model, eager.model):
            m.decoder.final_layer_norm.weight.mul_(UPDATE)
            m.encoder.block[2].layer[1].DenseReluDense.wo.weight.mul_(UPDATE)
        before = sum(tokens)
        tokens, seconds = eager_on(pool)  # eager's tokens with the updated weights: what a call counts for from here on
        eager_info["timed_pool_after_the_update"] = {"new_tokens": sum(tokens), "seconds": seconds, "new_tokens_per_s": sum(tokens) / seconds}
        return {"updated": ["decoder.final_layer_norm.weight", "encoder.block[2].layer[1].DenseReluDense.wo.weight"], "factor": UPDATE, "eager_new_tokens": [before, sum(tokens)]}

    def generator_edits():
        own = generator.stop_ids
        try:
            generator.max_new_tokens = SHORT
            fn(*pool[3])
            fn(*pool[8])
            generator.max_new_tokens = C.NEW
            generator.stop_ids = torch.tensor([C.EOS, *C.ALSO_STOP], device=own.device)
            fn(*pool[3])
            fn(*pool[8])
            C.sync()
        finally:
            generator.max_new_tokens, generator.stop_ids = C.NEW, own
        return {"max_new_tokens": SHORT, "stop_ids": [C.EOS, *C.ALSO_STOP], "calls": 4}

    def train_and_eval():
        model.train()
        try:
            for x in pool[:TRAINING]:
                fn(*x)
            C.sync()
        finally:
            model.eval()
        return {"calls_while_training": TRAINING}

    def take(name, event=None, measure=timing):
        """An event and the timing behind it. One that raises is said and counted; the next is made all the same."""
        try:
            if event:
                t = time.perf_counter()
                events[name] = dict(event(), seconds=time.perf_counter() - t)
            measure(name)
        except Exception as e:
            raised[name] = f"{type(e).__name__}: {e}"[:300]
            result.pop(name, None)

    take("at first")
    for name in EVENTS[:3]:
        take(name, measure=once)
    for name, event in zip(EVENTS[3:], (weight_update, generator_edits, train_and_eval)):
        take(name, event)

first = result.get("at first")
lines = ["speed, new tokens/s (each at least 90% of the first; the batches not seen in the timed pool's units):"]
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
result.update(failed=int(failed), lines=lines, timings=timings, events=events, raised=raised, eager=eager_info)
result["idle_contexts"] = IDLE_CONTEXTS
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
