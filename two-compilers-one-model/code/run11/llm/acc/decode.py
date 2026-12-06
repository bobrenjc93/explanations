"""decode.py --tree TREE --config FILE --out JSON [--label NAME] [--perturb]: check 1 of TASK.md, and with --perturb
the second half of check 3.

Check 1, on all four groups of prompts (32 windows of WikiText-2's test text), once the callable is warm:
  the greedy decode of bench.py   63 new tokens behind each window's first 64; the callable, eager bfloat16 and
       eager float32 each fed eager's previous token. At every step the callable's logits are eager's within the
       rule for half precision (equal within 1e-4, or no further from float32 than 10 times what eager is), and its
       most likely tokens are eager's as often as needed (bench.py's judge(); the tokens of the four groups are
       counted together: common.judge_groups says why).
  teacher-forced decoding of the text itself   the same 63 steps fed the text's own tokens. The perplexity of the
       63 predicted tokens per window (32 x 63 = 2,016 tokens, one perplexity) is within 2% of eager bfloat16's, and
       the callable's most likely token is eager's as often as needed (the same token rule).
"failed" is how many of the three do not hold; "lines" is what `check` prints.

--perturb: the model with OTHER WEIGHTS (common.perturb: every parameter times 1 + 0.1 * noise), compared with
eager copies of that model by the same rule. Run with a compile cache that the same state filled for the model as
it is (run_checks.py: the job xcache_NAME behind decode_NAME, one cache directory; cross_cache.py by hand), it is
check 3: a callable that took anything of the first model out of the cache computes with the wrong weights and
fails here. "compile_cache" says how many files the cache held when this process started.

Not judged, recorded: per group and per window figures; the rule for the logits in the teacher-forced decode; what
the callable left in the cache against what eager left in its own ("cache_left_behind").

REWRITTEN on 4 December 2026 (the ninth climb's file was lost): from TASK.md, bench.py, check.py and the lines the
sides' journals quote from it ("1997 of 2016 tokens eager's; logits at most 1.43 times eager's error", "perplexity
34.151 against 34.101", "decode.py --perturb on the filled compile cache")."""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

args = C.arguments(__doc__, more=(("--perturb", "the model with other weights (check 3, with the compile cache of a run without it)"),))
torch = C.use_tree(args.tree)


def files_in(directory):
    return sum(len(names) for _, _, names in os.walk(directory)) if directory and os.path.isdir(directory) else 0


def left_behind(mine, eager):
    """What the callable left in its cache against what eager left in its own: the positions, and the worst RMSE
    of a layer's keys or values (with the size of eager's)."""
    a, b = mine.cache.layers, eager.cache.layers
    off = max(max(C.rmse(x.keys.float(), y.keys.float()), C.rmse(x.values.float(), y.values.float())) for x, y in zip(a, b))
    size = max(torch.sqrt(torch.mean(y.values.double() ** 2)).item() for y in b)
    return {"positions_equal": all(int(x.cumulative_length) == int(y.cumulative_length) for x, y in zip(a, b)), "off_by": off, "size": size}


cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
cache_before = files_in(cache_dir)
began = time.perf_counter()
with torch.no_grad():
    model, groups, pool, config, mine, eager, gold, result = C.start(args, perturbed=args.perturb)
    result["perturbed"] = bool(args.perturb)
    result["compile_cache"] = {"dir": cache_dir, "files_at_start": cache_before}
    lanes = {"eager": eager, "gold": gold, "mine": mine}
    greedy, forced, nll, behind = [], [], {name: [] for name in lanes}, []
    for group in groups:
        out = C.decode(lanes, group, C.PREFIX, C.STEPS)
        one = C.judge(out["mine"], out["eager"], out["gold"])
        one["counts"] = C.tokens_of(out["mine"], out["eager"], out["gold"])
        greedy.append(one)
        behind.append(left_behind(mine, eager))
        text = [group[:, C.PREFIX + 1 + t:C.PREFIX + 2 + t].contiguous() for t in range(C.STEPS)]  # the token each step predicts
        out = C.decode(lanes, group, C.PREFIX, C.STEPS, forced=text)
        two = C.judge(out["mine"], out["eager"], out["gold"])
        two["counts"] = C.tokens_of(out["mine"], out["eager"], out["gold"])
        forced.append(two)
        target = torch.stack(text)  # [steps, batch, 1]
        for name in lanes:
            nll[name].append(-torch.log_softmax(out[name], -1).gather(-1, target).squeeze(-1).double())  # [steps, batch]
        del out
    result["compile_cache"]["files_at_end"] = files_in(cache_dir)

perplexity = {name: float(torch.exp(torch.cat(v, 1).mean())) for name, v in nll.items()}
per_window = {name: torch.exp(torch.cat(v, 1).mean(0)) for name, v in nll.items()}  # [32]
ratio = perplexity["mine"] / perplexity["eager"] - 1.0
window_ratio = (per_window["mine"] / per_window["eager"] - 1.0).abs()
whole, text_tokens = C.judge_groups(greedy), C.judge_groups(forced)
other, text_other = whole["tokens"] - whole["tokens_equal_to_eager"], text_tokens["tokens"] - text_tokens["tokens_equal_to_eager"]
greedy_ok = bool(whole["ok"])
perplexity_ok = bool(abs(ratio) <= C.PERPLEXITY_WITHIN)  # a perplexity that is not a number is not within anything
text_tokens_ok = bool(text_other <= text_tokens["tokens_other_allowed"])



def times(v):
    """A multiple of eager's error, for a line (eager with no error at all against float32 makes it astronomic)."""
    return f"{v:.2f}" if v < 1e6 else f"{v:.1e}"


lines = []
if args.perturb:
    lines.append(f"the model with other weights (check 3; the compile cache held {cache_before} files when this started):")
lines.append(f"greedy decode of {C.STEPS} new tokens on {C.WINDOWS} windows: " + (
    f"right ({whole['tokens_equal_to_eager']} of {whole['tokens']} tokens eager's, {whole['tokens_other_allowed']} others allowed; logits at most {times(whole['worst'])} times eager's error against float32)"
    if greedy_ok else "WRONG (" + "; ".join(
        ([f"logits up to {times(whole['worst'])} times eager's error against float32 at a step, {C.MULTIPLIER:.0f} allowed"] if not whole["logits_ok"] else [])
        + ([f"{other} of {whole['tokens']} tokens are not eager's, {whole['tokens_other_allowed']} allowed"] if other > whole["tokens_other_allowed"] else [])) + ")"))
lines.append(f"teacher-forced decode of the text itself: perplexity " + ("right" if perplexity_ok else "WRONG")
             + f" ({perplexity['mine']:.3f} against eager's {perplexity['eager']:.3f}, {100 * ratio:+.2f}%, {100 * C.PERPLEXITY_WITHIN:.0f}% allowed; float32 {perplexity['gold']:.3f})"
             + f"; its most likely token " + ("right" if text_tokens_ok else "WRONG")
             + f" ({text_tokens['tokens_equal_to_eager']} of {text_tokens['tokens']} eager's, {text_tokens['tokens_other_allowed']} others allowed)")
result.update(
    failed=int(not greedy_ok) + int(not perplexity_ok) + int(not text_tokens_ok), lines=lines,
    greedy=dict(whole, ok=greedy_ok, groups=greedy),
    teacher_forced={"perplexity_ok": perplexity_ok, "tokens_ok": text_tokens_ok, "perplexity": perplexity, "perplexity_off_eager": ratio,
                    "perplexity_within": C.PERPLEXITY_WITHIN, "tokens": dict(text_tokens, groups=forced),
                    "windows": {"worst_off_eager": float(window_ratio.max()), "beyond_the_bound_alone": int((window_ratio > C.PERPLEXITY_WITHIN).sum()),
                                "perplexity_eager": [round(float(v), 4) for v in per_window["eager"]], "perplexity_callable": [round(float(v), 4) for v in per_window["mine"]]}},
    cache_left_behind=behind)
result["info"]["seconds"] = time.perf_counter() - began
C.write(result, args.out)
