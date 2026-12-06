"""decode.py --tree TREE --config FILE --out JSON [--label NAME] [--perturb]: check 1 of TASK.md, and with --perturb
the second half of check 3.

Check 1, once the callable is warm (built and warmed as bench.py does it): its tokens and lengths against eager's
by the rule of task_common.py (token ids equal to eager's up to eager's first near-tie; the sequences of a setting
are judged together: every one right, at least 95% of them eager's whole), for
  the benchmark's settings on all 24 groups of prompts   the sixteen batches of the timed pool and the eight the
       callable has not been called with (384 sequences);
  four other settings of the generator   edited on the generator object the callable was built for (and on eager's
       alike), each on four groups (two of the timed pool, one of them a batch that runs to max_new_tokens, and
       two of the others: 64 sequences), each put back before the next:
         at most 12 new tokens;
         three stop tokens (`stop_ids` replaced by another tensor: the end of a sequence, a full stop, a comma);
         a stop set that never occurs (nothing stops early: every sequence gets max_new_tokens tokens);
         a stop set that holds every sequence's first token (everything stops at once: one step);
  the benchmark's settings again   on the same four groups.
"failed" is how many of the six do not hold (a setting that raises is one of them); "lines" is what `check` prints.

--perturb: the model with OTHER WEIGHTS (common.perturb: every parameter times 1 + 0.1 * noise), compared with
eager over a copy of that model by the same rule, the benchmark's settings on all 24 groups only. Run with a
compile cache that the same state filled for the model as it is (run_checks.py: the job xcache_NAME behind
decode_NAME, one cache directory), it is check 3: a callable that took anything of the first model out of the cache
computes with the wrong weights and fails here. "compile_cache" says how many files the cache held when this
process started.

Not judged, recorded ("sets"): per setting the batches' verdicts, eager's steps and new tokens, the smallest margin
of eager's decisions, and the seconds."""
import os, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__, more=(("--perturb", "the model with other weights (check 3, with the compile cache of a run without it)"),))
torch = C.use_tree(args.tree)

OTHER = (3, 12, 17, 20)  # the groups of the other settings: two of the timed pool (the batch of group 12 runs to max_new_tokens), two the callable has not been called with
SHORT = 12  # "at most 12 new tokens"
NEVER = 32127  # an id of the vocabulary that stands for no token (t5's vocabulary has 28 ids behind its last token)


def files_in(directory):
    return sum(len(names) for _, _, names in os.walk(directory)) if directory and os.path.isdir(directory) else 0


cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
cache_before = files_in(cache_dir)
began = time.perf_counter()
sets, lines, failed = {}, [], 0
with torch.no_grad():
    model, groups, pool, generator, fn, eager, result = C.start(args, perturbed=args.perturb)
    result["perturbed"] = bool(args.perturb)
    result["compile_cache"] = {"dir": cache_dir, "files_at_start": cache_before}
    both = (generator, eager)
    own_stop = {id(g): g.stop_ids for g in both}  # each generator's own tensor: what "put back" puts back
    device = generator.stop_ids.device
    firsts = []  # every sequence's first token under the benchmark's settings, for the groups of OTHER

    def batch(g):
        return pool[g] if g < C.POOL else C.prompts_of(groups[g])

    def decode(name, which, edit=None, keep_firsts=False):
        """One setting: EDIT made to the callable's generator and to eager's, the groups WHICH decoded by both and
        judged together, the benchmark's settings put back."""
        one, t0 = {"groups": list(which), "batches": []}, time.perf_counter()
        try:
            for g in both:
                if edit:
                    edit(g)
            for i in which:
                x = batch(i)
                ref = C.reference(eager, x)
                verdict = C.judge(fn(*x), ref)
                finite = ref["margins"][torch.isfinite(ref["margins"])]
                one["batches"].append(dict(verdict, group=i, steps=int(ref["lengths"].max()), new_tokens=ref["new_tokens"],
                                           smallest_margin=float(finite.min()) if finite.numel() else None))
                if keep_firsts and i in OTHER:
                    firsts.append(ref["tokens"][:, 0])
            one.update(C.judge_all(one["batches"]))
        except Exception as e:
            one.update(ok=False, raised=f"{type(e).__name__}: {e}"[:300])
        finally:
            for g in both:
                g.max_new_tokens, g.stop_ids = C.NEW, own_stop[id(g)]
        one["seconds"] = time.perf_counter() - t0
        sets[name] = one

    decode("the benchmark's settings, all 24 groups", range(C.GROUPS), keep_firsts=True)
    if not args.perturb:
        decode(f"at most {SHORT} new tokens", OTHER, lambda g: setattr(g, "max_new_tokens", SHORT))
        decode("three stop tokens", OTHER, lambda g: setattr(g, "stop_ids", torch.tensor([C.EOS, *C.ALSO_STOP], device=device)))
        decode("a stop set that never occurs", OTHER, lambda g: setattr(g, "stop_ids", torch.tensor([NEVER], device=device)))
        if firsts:
            every_first = torch.cat(firsts).unique()
            decode("a stop set that holds every sequence's first token", OTHER, lambda g: setattr(g, "stop_ids", every_first.clone()))
        else:
            sets["a stop set that holds every sequence's first token"] = {"ok": False, "raised": "the benchmark's settings raised: no first tokens to stop at"}
        decode("the benchmark's settings again", OTHER)
    result["compile_cache"]["files_at_end"] = files_in(cache_dir)

if args.perturb:
    lines.append(f"the model with other weights (check 3; the compile cache held {cache_before} files when this started):")
for name, one in sets.items():
    failed += not one["ok"]
    if "raised" in one:
        lines.append(f"{name}: raises: {one['raised'][:160]}")
    elif one["ok"]:
        lines.append(f"{name}: right ({one['whole']} of {one['sequences']} sequences eager's whole, {one['sequences'] - one['whole']} more right behind a near-tie of eager's)")
    else:
        bad = [b["group"] for b in one["batches"] if b["right"] < b["sequences"] or b["whole"] < b["sequences"]]
        lines.append(f"{name}: WRONG ({one['sequences'] - one['right']} of {one['sequences']} sequences are not eager's before eager's first near-tie; {one['whole']} eager's whole, "
                     f"{C.NEEDED:.0%} needed; groups {', '.join(map(str, bad))}" + (f"; {'; '.join(one['why'])[:200]}" if one.get("why") else "") + ")")
result.update(failed=int(failed), lines=lines, sets=sets)
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
