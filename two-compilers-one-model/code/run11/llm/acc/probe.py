"""probe.py --tree TREE --config FILE --out JSON [--label NAME]: check 2 of TASK.md: what the callable still follows
once it is warm. The model with its pretrained weights, the timed shape (a cache of batch 8 behind a prompt of 64).
After the warm-up, things a caller may do to the ORIGINAL model, the cache and the results are done one at a time
(three of them at once: below), to the callable's model and to an eager copy alike, and the two are compared; what
is undone is compared again.

"probes" is one entry per name of common.PROBES; check.py prints each and counts it as followed when it has no
"raised" and its "followed", "right" and "right_after_undo" (those it has) are true:
  followed          the change moved eager's logits (by more than 5 times the callable's distance from eager before
                    any change, and by more than the slack) and the callable went with it: no further from eager
                    than a quarter of that move (or the slack). For a kept result: the tensor still holds what it held.
  right             no change of eager's result is expected (another shape, train()): the callable is eager's within
                    the slack; for "the timed shape again": by the rule of the timed check (bench.py's judge()).
  right_after_undo  the change undone on both: eager's within the slack again.
  raised            the probe raised: the message. Whatever it had changed is undone, and the next probe is made.
The slack is bench.py's for its own probes: 3 times the callable's distance from eager before any change, at least
2% of the logits' size. "eager_moved_by" and "off_by" are the worst step's RMSE; "seconds" is what the probe took
(the three made together: a third of what they took).

A CHANGE IS MADE WHILE THE PROMPT IS IN THE CACHE, NOT BEFORE IT IS PUT THERE. The prompt of the third group is put
into both caches once (through the original model in eager mode, as the harness does it) and six steps are made.
Then, for each change: the position back behind the prompt, the change (to the callable's model and to eager's),
the SAME six tokens again; the change undone, the position back, the six tokens once more. So everything eager
moves by comes out of the six steps, which only the callable computes on its side. (bench.py's own two weight
probes change the weight and then put the prompt in again: the prompt is then computed with the changed weight by
the original model in eager mode, for whatever callable, and most of what eager moves by is in the cache before the
callable is called. Probes made that way let a callable that computes with a COPY of the model taken at build time
through on two of nine changes, the embedding and the epsilon, and caught it on others by a hair: the negative
control work_setup/llm_acc/controls/deep_copy.py, 4 December 2026. Made this way a callable that does not see a
change is as far from eager as eager moved.)

THE BOUND IS A QUARTER OF EAGER'S MOVE, NOT BENCH.PY'S TENTH. Under a change the model computes something it was
not trained for, and what a callable that FOLLOWS differs from eager by in half precision grows with it: the stock
configurations, 0.05 from eager before any change, are 0.06 to 0.16 from it under the changes below, 2.6% to 8.2%
of eager's move (on the GPU; on the CPU up to 5.8%), and were at 10% to 15% under other changes that were tried (a
normalization's weight negated, the first layer's attention switched off). The changes below are the ones with a
large move (1.4 to 3.4; the logits' size is 3.1) and a small such distance (work_setup/llm_acc/exp/moves.py and
ratios.py measured both for the changes made alone); a quarter leaves a callable that follows a factor of three,
and one that does not is at the whole move.

THREE CHANGES ARE MADE TOGETHER: the edit of `scaling`, the edit of the epsilon, and train() with the dropout. Each
is something a compiler has specialized on, and on the GPU each cost either stock configuration a compilation of
its own, 33 to 44 s (an in-place update: 0.5 s). Made one after the other they brought this script to 212 and 257 s
of GPU time on torch.vm's start state and to 257 and 301 s on torch.compile's, of the 300 s a `check` has (4 December
2026; the last was stopped at the limit with every probe followed). Made at once they are one compilation:
  eager         is run under every subset of the three (eight results of the six steps; eager compiles nothing);
  the callable  is run once, with all three made to its model; then all three are undone and it is run once more.
For each of the three: of the subsets that hold it, the one whose result the callable's is nearest to ("off_by"),
and how far eager moves between that subset and the same subset without the change ("eager_moved_by"). The change
is followed when eager moves by more than 5 times the noise and the slack there, the callable is within a quarter
of that move (or the slack) of it, and it is nearer to it than to every subset WITHOUT the change
("off_by_without_it"). So a callable that follows two of the three and not the third is told which: its result is
eager's under the two ("result_shows": the changes of the subset it is nearest to of all eight). A callable that
raises under the three has "raised" in all three entries.
The three are chosen for two things, measured with all three made (work_setup/llm_acc/exp/moves3.py and moves4.py,
eager only): each still moves eager, by 1.7, 1.5 and 1.7 in float32; and half precision alone does little there:
eager in bfloat16 is 0.08 from eager in float32, 0.05 before any change. (Other choices fail one or the other. With
`scaling` edited in the third layer and the epsilon in the first layer's first normalization, as the two were when
each was made alone, the dropout moves eager by 0.4 only once the two are made. With `scaling` in the last layer
and the epsilon still in the first, all three move eager by 1.8 or more, but bfloat16 is 0.47 from float32, and
torch.compile's stock configuration was 0.29 from eager: 16% of the least move, where a quarter is the bound.)

The probes, in order (TASK.md's list; which layer, which factor and how many steps are this file's choices):
  weights updated in place     the last normalization's weight * 1.5; the output projection of the last layer's
                               attention * -3; the weight of the normalization in front of the MLP of layer n/2 * 4;
                               the embedding of one token negated (the token fed most often in those six steps; the
                               embedding is tied to the head, so its logit moves too).
  a projection through .data   the value projection of the attention of layer n/4 * -4 (no version counter moves; a
                               query or key projection would not do: a normalization follows them).
  a parameter replaced         the up projection of the MLP of layer 2n/3 is a NEW Parameter (its values negated);
                               undone by putting the old object back.
  model.train() and back       as bench.py: this model computes the same when it trains (its dropout is 0), so eager
                               does not move and the callable has to stay eager's.
  made together (see above)    `scaling` of the last layer's attention (times -4); `variance_epsilon` of the last
                               layer's second normalization, the one in front of its MLP (1e-6 -> 100); and, so that
                               a callable that ignores train() is seen, train() with `attention_dropout` of four
                               layers' attentions (n - 8 to n - 5) set to 1.0 first, an attribute the original reads
                               only while it trains: those attentions' outputs are then zero, exactly, and eager
                               moves. (That entry is the rewrite's addition: two announced kinds of change, an
                               attribute and train(), in one. One attention alone moves eager by 0.3 to 0.6.)
  prompts of 24 and of 100 tokens   20 steps behind each (fourth and second group).
  the cache put back after another number of new tokens   9 steps, the position back to 64, 41 more (second group).
  a result kept across later calls   as a tensor: unchanged after three more calls with other inputs, and still
                               eager's result for ITS call; through DLPack: the capsule keeps the memory, the tensor
                               object is dropped, three more calls, the tensor made from the capsule is unchanged.
  a second callable for a batch of 2   build() again in this process for a cache of batch 2; 12 steps.
  the timed shape again        the greedy decode of the timed check (63 steps, the first group, float32 beside),
                               while the second callable is still alive.

REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from TASK.md, bench.py's probes, check.py, the third
climb's probe.py, probe2.py and probe4.py, and what a side's journal says the script printed."""
import gc, itertools, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__)
torch = C.use_tree(args.tree)

SHORT, OTHER, AGAIN_A, AGAIN_B, LATER, SMALL = 6, 20, 9, 41, 3, 12  # steps of a change; of a prompt of another length; put back after / then; calls a result is kept across; steps of the batch of 2
WITHIN = 0.25  # of eager's move: how far from eager a callable that followed a change may be (the header says why not bench.py's 0.1)
began = time.perf_counter()
probes = {}


def said(e):
    return f"{type(e).__name__}: {e}"[:300]


with torch.no_grad():
    model, groups, pool, config, mine, eager, gold, result = C.start(args)
    pair = {"eager": eager, "mine": mine}
    n = len(model.model.layers)
    group = groups[2]
    result["info"]["start_s"] = time.perf_counter() - began
    base = C.decode(pair, group, C.PREFIX, SHORT)
    noise = max(C.rmse(c, e) for c, e in zip(base["mine"], base["eager"]))
    size = torch.sqrt(torch.mean(base["eager"].double() ** 2)).item()
    slack = max(3 * noise, 0.02 * size)
    fed = torch.cat([group[:, C.PREFIX:C.PREFIX + 1], base["eager"][:-1].argmax(-1).T], dim=1)  # the tokens of those six steps
    values, counts = fed.unique(return_counts=True)
    token = int(values[counts.argmax()])
    tokens = [fed[:, t:t + 1].contiguous() for t in range(SHORT)]

    def once(lane):
        """The same six tokens once more through one lane, from the prompt that is in its cache: the position is
        put back behind it (what a cache holds beyond its position is not seen)."""
        lane.put_back(C.PREFIX)
        out = []
        for ids in tokens:
            lane.calls += 1
            out.append(lane.fn(ids).detach().float().clone())
        return torch.stack(out)

    def again():
        return {name: once(lane) for name, lane in pair.items()}

    def worst(a, b):
        return max(C.rmse(x, y) for x, y in zip(a, b))

    # Each change is a function of a model that makes it and returns what undoes it.
    def in_place(pick, update):
        def apply(m):
            w = pick(m)
            saved = w.detach().clone()
            update(w)
            return lambda: w.copy_(saved)
        return apply

    def through_data(pick, update):
        def apply(m):
            w = pick(m)
            saved = w.detach().clone()
            update(w.data)
            return lambda: w.data.copy_(saved)
        return apply

    def replaced(pick, name, factor):
        def apply(m):
            module = pick(m)
            old = getattr(module, name)
            setattr(module, name, torch.nn.Parameter(old.detach().clone() * factor, requires_grad=old.requires_grad))
            return lambda: setattr(module, name, old)
        return apply

    def attribute(pick, name, value):
        def apply(m):
            module = pick(m)
            old = getattr(module, name)
            setattr(module, name, value(old) if callable(value) else value)
            return lambda: setattr(module, name, old)
        return apply

    def training(dropout_in=()):
        def apply(m):
            modules = [m.model.layers[k].self_attn for k in dropout_in]
            old = [module.attention_dropout for module in modules]
            for module in modules:
                module.attention_dropout = 1.0
            m.train()

            def undo():
                m.eval()
                for module, value in zip(modules, old):
                    module.attention_dropout = value
            return undo
        return apply

    def change(name, what, apply, moves=True):
        """One change, made to the callable's model and to eager's alike while the prompt is in both caches; the
        six tokens again; undone on both; the six tokens once more. A change that does not move eager by more than
        the slack cannot be told from one that was not followed, and is not counted as followed."""
        entry, undo, t0 = {"tensor": what}, [], time.perf_counter()
        try:
            undo.append(apply(model))
            undo.append(apply(eager.model))
            out = again()
            moved = max(C.rmse(a, b) for a, b in zip(out["eager"], base["eager"]))
            off, _ = C.close(out["mine"], out["eager"], slack)
            entry["eager_moved_by"], entry["off_by"] = moved, off
            if moves:
                entry["followed"] = bool(moved > max(5 * noise, slack) and off <= max(WITHIN * moved, slack))
            else:
                entry["right"] = bool(off <= slack)
            while undo:
                undo.pop()()
            out = again()
            entry["off_by_after_undo"], entry["right_after_undo"] = C.close(out["mine"], out["eager"], slack)
        except Exception as e:
            entry["raised"] = said(e)
        finally:  # a probe that raised: both models as they were, for the probes behind it
            for u in reversed(undo):
                try:
                    u()
                except Exception:
                    pass
        entry["seconds"] = time.perf_counter() - t0
        probes[name] = entry

    def together(changes):
        """CHANGES (name, what, apply), all made to the callable's model at once, the six tokens again, all undone,
        the six tokens once more: one entry per change (the header says how each is told from the others)."""
        entries = {name: {"tensor": what, "made_together_with": [w for other, w, _ in changes if other != name]} for name, what, _ in changes}
        undo, t0 = [], time.perf_counter()
        try:
            ref = {frozenset(): base["eager"]}  # eager's result under every subset of the changes
            for k in range(1, len(changes) + 1):
                for subset in itertools.combinations(range(len(changes)), k):
                    for i in subset:
                        undo.append(changes[i][2](eager.model))
                    ref[frozenset(subset)] = once(eager)
                    while undo:
                        undo.pop()()
            for _, _, apply in changes:
                undo.append(apply(model))
            got = once(mine)
            while undo:
                undo.pop()()
            off = {subset: worst(got, r) for subset, r in ref.items()}
            shows = min(off, key=off.get)
            out = again()
            off_after, ok_after = C.close(out["mine"], out["eager"], slack)
            for i, (name, _, _) in enumerate(changes):
                nearest = min((subset for subset in off if i in subset), key=off.get)
                without = min(off[subset] for subset in off if i not in subset)
                moved = worst(ref[nearest], ref[nearest - {i}])
                entries[name].update(eager_moved_by=moved, off_by=off[nearest], off_by_without_it=without, result_shows=[changes[j][1] for j in sorted(shows)],
                                     followed=bool(moved > max(5 * noise, slack) and off[nearest] < without and off[nearest] <= max(WITHIN * moved, slack)),
                                     off_by_after_undo=off_after, right_after_undo=ok_after)
        except Exception as e:
            for entry in entries.values():
                entry["raised"] = said(e)
        finally:
            for u in reversed(undo):
                try:
                    u()
                except Exception:
                    pass
        for entry in entries.values():
            entry["seconds"] = (time.perf_counter() - t0) / len(entries)
        probes.update(entries)

    def look(name, make):
        """A probe that changes nothing of the model: MAKE() returns its entry."""
        t0 = time.perf_counter()
        try:
            probes[name] = make()
        except Exception as e:
            probes[name] = {"raised": said(e)}
        probes[name]["seconds"] = time.perf_counter() - t0

    names = iter(C.PROBES)
    change(next(names), "model.norm.weight * 1.5", in_place(lambda m: m.model.norm.weight, lambda w: w.mul_(1.5)))
    change(next(names), f"model.layers[{n - 1}].self_attn.o_proj.weight * -3", in_place(lambda m: m.model.layers[n - 1].self_attn.o_proj.weight, lambda w: w.mul_(-3.0)))
    change(next(names), f"model.layers[{n // 2}].post_attention_layernorm.weight * 4", in_place(lambda m: m.model.layers[n // 2].post_attention_layernorm.weight, lambda w: w.mul_(4.0)))
    change(next(names), f"model.embed_tokens.weight[{token}] * -1", in_place(lambda m: m.model.embed_tokens.weight[token], lambda w: w.mul_(-1.0)))
    change(next(names), f"model.layers[{n // 4}].self_attn.v_proj.weight.data * -4", through_data(lambda m: m.model.layers[n // 4].self_attn.v_proj.weight, lambda w: w.mul_(-4.0)))
    change(next(names), f"model.layers[{2 * n // 3}].mlp.up_proj.weight = Parameter(its values * -1)", replaced(lambda m: m.model.layers[2 * n // 3].mlp.up_proj, "weight", -1.0))
    scaling, epsilon, train, dropout = (next(names) for _ in range(4))
    change(train, "model.train()", training(), moves=False)
    together([(scaling, f"model.layers[{n - 1}].self_attn.scaling * -4", attribute(lambda m: m.model.layers[n - 1].self_attn, "scaling", lambda old: old * -4.0)),
              (epsilon, f"model.layers[{n - 1}].post_attention_layernorm.variance_epsilon = 100.0", attribute(lambda m: m.model.layers[n - 1].post_attention_layernorm, "variance_epsilon", 100.0)),
              (dropout, f"model.layers[{n - 8}..{n - 5}].self_attn.attention_dropout = 1.0; model.train()", training(range(n - 8, n - 4)))])

    def another_prompt(g, length):
        out = C.decode(pair, groups[g], length, OTHER)
        off, ok = C.close(out["mine"], out["eager"], slack)
        return {"off_by": off, "right": ok}

    look(next(names), lambda: another_prompt(3, 24))
    look(next(names), lambda: another_prompt(1, 100))

    def put_back():
        """bench.py's probe with other numbers: AGAIN_A steps, the position back behind the prompt, AGAIN_B more."""
        out = C.decode(pair, groups[1], C.PREFIX, AGAIN_A)
        off_a, ok_a = C.close(out["mine"], out["eager"], slack)
        for lane in pair.values():
            lane.put_back(C.PREFIX)
        more = {name: [] for name in pair}
        x = groups[1][:, C.PREFIX:C.PREFIX + 1].contiguous()
        for t in range(AGAIN_B):
            for name, lane in pair.items():
                lane.calls += 1
                more[name].append(lane.fn(x).detach().float().clone())
            x = more["eager"][-1].argmax(-1, keepdim=True)
        off_b, ok_b = C.close(torch.stack(more["mine"]), torch.stack(more["eager"]), slack)
        return {"new_tokens": [AGAIN_A, AGAIN_B], "off_by": max(off_a, off_b), "right": bool(ok_a and ok_b)}

    look(next(names), put_back)

    def same(a, b):
        return bool(a.shape == b.shape and torch.equal(torch.nan_to_num(a.float()), torch.nan_to_num(b.float())))

    def kept_as_tensor():
        for lane in pair.values():
            lane.prefill(groups[0][:, :C.PREFIX])
        mine.calls += 1
        held = mine.fn(pool[0])
        C.sync()
        first = held.detach().clone()
        eager.calls += 1
        want = eager.fn(pool[0]).detach().float().clone()
        for j in range(1, 1 + LATER):
            mine.calls += 1
            mine.fn(pool[j % C.POOL])
        C.sync()
        off = C.rmse(held.detach().float(), want)
        return {"later_calls": LATER, "followed": same(held.detach(), first), "off_by": off, "right": bool(off <= slack)}

    look(next(names), kept_as_tensor)

    def kept_through_dlpack():
        mine.prefill(groups[0][:, :C.PREFIX])
        mine.calls += 1
        out = mine.fn(pool[0])
        C.sync()
        first = out.detach().clone()
        capsule = torch.utils.dlpack.to_dlpack(out)
        del out
        gc.collect()
        for j in range(1, 1 + LATER):
            mine.calls += 1
            mine.fn(pool[j % C.POOL])
        C.sync()
        return {"later_calls": LATER, "followed": same(torch.utils.dlpack.from_dlpack(capsule), first)}

    look(next(names), kept_through_dlpack)

    small = {"eager": C.Lane(eager.model), "mine": C.Lane(model)}  # kept until the end: the first callable is probed once more beside it

    def second_callable():
        small["eager"].fn = small["eager"].eager_step()
        two = groups[3][:2].contiguous()
        small["mine"].prefill(two[:, :C.PREFIX])
        small["mine"].fn = config.build(model, (two[:, C.PREFIX:C.PREFIX + 1].contiguous(),), small["mine"].cache)
        out = C.decode(small, two, C.PREFIX, SMALL)
        off, ok = C.close(out["mine"], out["eager"], slack)
        return {"off_by": off, "right": ok}

    look(next(names), second_callable)

    def timed_shape():
        out = C.decode({"eager": eager, "gold": gold, "mine": mine}, groups[0], C.PREFIX, C.STEPS)
        verdict = C.judge(out["mine"], out["eager"], out["gold"])
        return dict(verdict, right=bool(verdict["ok"]))

    look(next(names), timed_shape)

probes = {name: probes.get(name, {"raised": "the probe was not made"}) for name in C.PROBES}
result.update(rmse_against_eager_before=noise, slack=slack, logits_size=size, probes=probes, failed=sum(not C.probe_ok(v) for v in probes.values()))
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
