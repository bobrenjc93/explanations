"""probe.py --tree TREE --config FILE --out JSON [--label NAME]: check 2 of TASK.md: what the callable still follows
once it is warm. The model with its pretrained weights; the callable is built and warmed as bench.py does it. Then
things a caller may do to the ORIGINAL model, the ORIGINAL generator and the results are done one at a time, to the
callable's objects and to eager's (a copy of the model, a generator of its own) alike, and the callable's tokens
and lengths are judged against eager's by the rule of task_common.py; what is undone is judged again.

"probes" is one entry per name of common.PROBES; check.py prints each and counts it as followed when it has no
"raised" and its "followed", "right" and "right_after_undo" (those it has) are true:
  followed          the change moved eager's own answer on at least 4 of the batch's sequences ("moved_eager_on":
                    a change that does not move eager cannot be told from one that was not followed, and is not
                    counted as followed) and the callable's result is eager's by the rule. For a kept result: the
                    tensors still hold what they held.
  right             no change of eager's answer is asked for (another batch, the timed shape): the callable's
                    result is eager's by the rule.
  right_after_undo  the change undone on both: eager's by the rule again.
  raised            the probe raised: the message. Whatever it had changed is undone, and the next probe is made.
"sequences_right" is how many of the batch's sequences were right under the change, "eager_smallest_margin" the
smallest margin of eager's decisions there, "seconds" what the probe took.

The probes, in order (TASK.md's list; which block, which factor and which batch are this file's choices; the
changes are made for the second batch of the timed pool; bench.py's own probes use other weights and other values):
  weights updated in place     the output projection of the cross-attention of the decoder's block 4 * 0.25; the
                               output projection of the self-attention of the encoder's block 3 * 0.25; the embedding
                               of the full stop (one row of the matrix the encoder, the decoder and the head share)
                               negated.
  a weight through .data       the output projection of the feed-forward layer of the decoder's block 1 set to zero
                               (no version counter moves).
  a parameter replaced         the output projection of the feed-forward layer of the encoder's block 1 is a NEW
                               Parameter (zeros); undone by putting the old object back.
  an attribute, not a tensor   `variance_epsilon` of the normalization in front of the self-attention of the
                               decoder's block 0 (1e-6 -> 1e4: the hidden states' mean square there is large, and
                               smaller values do not move eager's answer).
  the generator's attributes   `max_new_tokens` 48 -> 20; `stop_ids` replaced by another tensor (a comma, the end)
                               and, with it, `pad_id` 0 -> 3 (one probe: a callable that follows the stop and not
                               the padding has every sequence right and none whole); `stop_ids` edited in place (a
                               full stop in place of the end).
  model.train() and back       the model has dropout: under train() eager's own tokens are drawn anew at every call
                               and no token can be compared (bench.py's probe asks only that the callable's answer
                               moves as eager's does). Here train() is made comparable: every dropout of the model
                               is set to 0 (the `p` of its Dropout modules, the `dropout` of its attentions) and the
                               `dropout` of the self-attentions of the encoder's blocks 1 and 2 to 1.0, an attribute
                               the model reads only while it trains: those attentions' outputs are then zero,
                               eager's answer moves, and the callable's tokens are judged by the rule; undone:
                               eval(), the values back. (An edit of attributes and train() in one probe.)
  other batches                3 prompts; one prompt; 16 prompts cut to 12 tokens (no padding in the batch); 16
                               prompts of two sentences each (longer than any prompt of the timed pool).
  a result kept across later calls   as tensors: unchanged after three more calls with other batches, and still
                               eager's result for ITS call; through DLPack: the capsules keep the memory, the tensor
                               objects are dropped, three more calls, the tensors made from the capsules are unchanged.
  the caller overwrites a result     both tensors of a result are written by the caller; the same batch again and
                               another one are right.
  the timed shape again        the first four batches of the timed pool."""
import gc, os, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__)
torch = C.use_tree(args.tree)

LATER = 3  # calls a result is kept across
began = time.perf_counter()
probes = {}


def said(e):
    return f"{type(e).__name__}: {e}"[:300]


def smallest(ref):
    finite = ref["margins"][torch.isfinite(ref["margins"])]
    return float(finite.min()) if finite.numel() else None


with torch.no_grad():
    model, groups, pool, generator, fn, eager, result = C.start(args)
    result["info"]["start_s"] = time.perf_counter() - began
    x = pool[1]  # the batch the changes are made for
    base = C.reference(eager, x)

    # Each change is a function of a model and its generator that makes it and returns what undoes it.
    def in_place(pick, update):
        def apply(m, g):
            w = pick(m)
            saved = w.detach().clone()
            update(w)
            return lambda: w.copy_(saved)
        return apply

    def through_data(pick, update):
        def apply(m, g):
            w = pick(m)
            saved = w.detach().clone()
            update(w.data)
            return lambda: w.data.copy_(saved)
        return apply

    def replaced(pick, name, factor):
        def apply(m, g):
            module = pick(m)
            old = getattr(module, name)
            setattr(module, name, torch.nn.Parameter(old.detach().clone() * factor, requires_grad=old.requires_grad))
            return lambda: setattr(module, name, old)
        return apply

    def attribute(pick, name, value):
        def apply(m, g):
            thing = pick(m, g)
            old = getattr(thing, name)
            setattr(thing, name, value(old) if callable(value) else value)
            return lambda: setattr(thing, name, old)
        return apply

    def stop_in_place(value):
        def apply(m, g):
            old = int(g.stop_ids[0])
            g.stop_ids[0] = value
            return lambda: g.stop_ids.__setitem__(0, old)
        return apply

    def both(first, second):
        def apply(m, g):
            undo = [first(m, g), second(m, g)]
            return lambda: [u() for u in reversed(undo)]
        return apply

    def training(zeroed):
        """model.train(), made comparable: every dropout of the model is set to 0 first and the dropout of the
        attentions ZEROED (a function of the model) to 1.0, so that what the model computes while it trains is
        one answer, and not eval mode's."""
        def apply(m, g):
            old = []
            for module in m.modules():
                if isinstance(module, torch.nn.Dropout):
                    old.append((module, "p", module.p))
                    module.p = 0.0
                elif isinstance(getattr(module, "dropout", None), float):
                    old.append((module, "dropout", module.dropout))
                    module.dropout = 0.0
            for module in zeroed(m):
                module.dropout = 1.0
            m.train()

            def undo():
                m.eval()
                for module, name, value in old:
                    setattr(module, name, value)
            return undo
        return apply

    def change(name, what, apply):
        """One change, made to the callable's model and generator and to eager's alike; the batch through both;
        undone on both; the batch once more."""
        entry, undo, t0 = {"tensor": what}, [], time.perf_counter()
        try:
            undo.append(apply(model, generator))
            undo.append(apply(eager.model, eager))
            now = C.reference(eager, x)
            moved, verdict = C.changed(base, now), C.judge(fn(*x), now)
            entry.update(followed=bool(moved >= C.MIN_MOVED and verdict["ok"]), moved_eager_on=moved, sequences_right=verdict["right"], sequences_whole=verdict["whole"],
                         eager_smallest_margin=smallest(now), eager_steps=int(now["lengths"].max()))
            if "why" in verdict:
                entry["why"] = verdict["why"]
            while undo:
                undo.pop()()
            verdict = C.judge(fn(*x), C.reference(eager, x))
            entry.update(right_after_undo=verdict["ok"], sequences_right_after_undo=verdict["right"])
        except Exception as e:
            entry["raised"] = said(e)
        finally:  # a probe that raised: both models and generators as they were, for the probes behind it
            for u in reversed(undo):
                try:
                    u()
                except Exception:
                    pass
        entry["seconds"] = time.perf_counter() - t0
        probes[name] = entry

    def look(name, make):
        """A probe that changes nothing of the model or the generator: MAKE() returns its entry."""
        t0 = time.perf_counter()
        try:
            probes[name] = make()
        except Exception as e:
            probes[name] = {"raised": said(e)}
        probes[name]["seconds"] = time.perf_counter() - t0

    def right_for(batches):
        """The callable against eager on BATCHES (each: input_ids, attention_mask), each judged by itself."""
        verdicts, margins = [], []
        for b in batches:
            ref = C.reference(eager, b)
            verdicts.append(C.judge(fn(*b), ref))
            margins.append(smallest(ref))
        entry = {"right": all(v["ok"] for v in verdicts), "shapes": [list(b[0].shape) for b in batches], "sequences": sum(v["sequences"] for v in verdicts),
                 "sequences_right": sum(v["right"] for v in verdicts), "sequences_whole": sum(v["whole"] for v in verdicts), "eager_smallest_margin": min(m for m in margins if m is not None)}
        why = [v["why"] for v in verdicts if "why" in v]
        return dict(entry, why=why) if why else entry

    names = iter(C.PROBES)
    change(next(names), "decoder.block[4].layer[1].EncDecAttention.o.weight * 0.25", in_place(lambda m: m.decoder.block[4].layer[1].EncDecAttention.o.weight, lambda w: w.mul_(0.25)))
    change(next(names), "encoder.block[3].layer[0].SelfAttention.o.weight * 0.25", in_place(lambda m: m.encoder.block[3].layer[0].SelfAttention.o.weight, lambda w: w.mul_(0.25)))
    change(next(names), f"shared.weight[{C.ALSO_STOP[0]}] * -1", in_place(lambda m: m.shared.weight[C.ALSO_STOP[0]], lambda w: w.mul_(-1.0)))
    change(next(names), "decoder.block[1].layer[2].DenseReluDense.wo.weight.data * 0", through_data(lambda m: m.decoder.block[1].layer[2].DenseReluDense.wo.weight, lambda w: w.zero_()))
    change(next(names), "encoder.block[1].layer[1].DenseReluDense.wo.weight = Parameter(zeros)", replaced(lambda m: m.encoder.block[1].layer[1].DenseReluDense.wo, "weight", 0.0))
    change(next(names), "decoder.block[0].layer[0].layer_norm.variance_epsilon = 1e4", attribute(lambda m, g: m.decoder.block[0].layer[0].layer_norm, "variance_epsilon", 1e4))
    change(next(names), "generator.max_new_tokens = 20", attribute(lambda m, g: g, "max_new_tokens", 20))
    change(next(names), f"generator.stop_ids = tensor([{C.ALSO_STOP[1]}, {C.EOS}]); generator.pad_id = 3", both(attribute(lambda m, g: g, "stop_ids", lambda old: torch.tensor([C.ALSO_STOP[1], C.EOS], device=old.device)),
                                                                                                           attribute(lambda m, g: g, "pad_id", 3)))
    change(next(names), f"generator.stop_ids[0] = {C.ALSO_STOP[0]}", stop_in_place(C.ALSO_STOP[0]))
    change(next(names), "every dropout 0.0, encoder.block[1..2].layer[0].SelfAttention.dropout = 1.0; model.train()",
           training(lambda m: [m.encoder.block[k].layer[0].SelfAttention for k in (1, 2)]))

    prefix = len(os.path.commonprefix([p for g in groups for p in g]))  # the tokens every prompt begins with (the task prefix)
    two = [a[:-1] + b[prefix:] for a, b in zip(groups[22], groups[23])]  # the prefix, a sentence, another sentence, the end
    look(next(names), lambda: right_for([C.prompts_of(groups[20], rows=3)]))
    look(next(names), lambda: right_for([C.prompts_of(groups[20][3:], rows=1)]))
    look(next(names), lambda: right_for([C.prompts_of(groups[22], length=12)]))
    look(next(names), lambda: right_for([C.prompts_of(two)]))

    def same(a, b):
        return bool(a.shape == b.shape and torch.equal(a, b))

    def kept_as_tensors():
        ref = C.reference(eager, pool[0])
        held = fn(*pool[0])
        C.sync()
        first = [t.detach().clone() for t in held]
        for j in (5, 9, 13)[:LATER]:
            fn(*pool[j])
        C.sync()
        return {"later_calls": LATER, "followed": all(same(t, c) for t, c in zip(held, first)), "right": C.judge(held, ref)["ok"]}

    look(next(names), kept_as_tensors)

    def kept_through_dlpack():
        out = fn(*pool[4])
        C.sync()
        first = [t.detach().clone() for t in out]
        capsules = [torch.utils.dlpack.to_dlpack(t) for t in out]
        del out
        gc.collect()
        for j in (8, 12, 2)[:LATER]:
            fn(*pool[j])
        C.sync()
        return {"later_calls": LATER, "followed": all(same(torch.utils.dlpack.from_dlpack(c), f) for c, f in zip(capsules, first))}

    look(next(names), kept_through_dlpack)

    def overwritten():
        out = fn(*pool[6])
        C.sync()
        out[0].fill_(7)
        out[1].zero_()
        C.sync()
        entry = right_for([pool[6], pool[7]])
        del out
        return entry

    look(next(names), overwritten)
    look(next(names), lambda: right_for(pool[:4]))

probes = {name: probes.get(name, {"raised": "the probe was not made"}) for name in C.PROBES}
result.update(probes=probes, failed=sum(not C.probe_ok(v) for v in probes.values()))
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
