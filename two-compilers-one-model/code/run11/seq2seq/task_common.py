"""task_common.py: the model, the prompts and the rule a result is judged by, for task `seq2seq` (greedy generation
with early exit on the encoder-decoder model t5-small). bench.py, tools/survey.py and the checks import it as C;
nothing here imports torch before use_torch() is called.

  torch = C.use_torch()
  model, groups, stop, pad = C.load()            # the model on the GPU; 24 groups of 16 prompts; stop ids; pad id
  prompts = C.prompts_of(groups[i])              # (input_ids [16, L], attention_mask [16, L]): L is the group's
                                                 # longest prompt; prompts_of(g, rows=5), prompts_of(g, length=12)
  generator = C.generator_for(model, stop, pad)  # stock.Greedy(model, its own copy of stop, NEW, pad)
  ref = C.reference(eager, prompts)              # eager's tokens, lengths and the margin of every decision
  verdict = C.judge(fn(*prompts), ref)           # {"ok", "sequences", "right", "whole", "with_a_near_tie"}
  moved = C.changed(ref_before, ref_after)       # on how many sequences eager's own answer moved

The rule (TASK.md): token ids are compared, not logits. A sequence is RIGHT when its tokens are eager's at every
step before eager's first near-tie (a margin under TIE between eager's two most likely tokens) and, where eager had
no near-tie, its length is eager's too. It is eager's WHOLE when every token (the padding behind the last one too)
and the length are eager's. A result is ok when every sequence is right and at least NEEDED of them are whole."""
import importlib.util
import re

CHECKPOINT = "/home/dev/local/hill11/dl/t5-small"
WIKITEXT = "/home/dev/local/suite/dl/wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEVICE = "cuda"
PREFIX = "translate English to German: "  # one of the tasks t5-small was trained on
BATCH, NEW = 16, 48  # prompts a call, new tokens a sequence at most
GROUPS, POOL = 24, 16  # groups of BATCH prompts; the first POOL are the timed pool
WORDS = (5, 16)  # a sentence of the text is a prompt when it has this many words (a comma counts as one)
SKIP = (93, 189, 308)  # sentences left out (their place among such sentences): eager's own decision between two tokens is nearly a tie somewhere in them
PAD, EOS = 0, 1  # t5's ids: the padding (also the decoder's first input) and the end of a sequence
ALSO_STOP = (5, 6)  # the ids of "." and ",": what a probe or a check adds to the stop ids
TIE, NEEDED = 1e-3, 0.95

torch = None


def use_torch():
    """Imports torch (the tree the process was started for) for this module and returns it."""
    global torch
    import torch

    return torch


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load():
    """(model, groups, stop, pad): t5-small in float32 and eval mode; 24 groups of 16 prompts, each prompt the token
    ids of PREFIX and one sentence of WikiText-2's test text (the sentences of plain words and commas that have
    WORDS words, in the text's order, each once; written as plain text: no space in front of a comma or the full
    stop); the ids of the stop tokens (the end of a sequence); the id that stands behind a sequence's last token."""
    import pyarrow.parquet as pq
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    if (tokenizer.pad_token_id, tokenizer.eos_token_id) != (PAD, EOS) or tokenizer.convert_ids_to_tokens(list(ALSO_STOP)) != [".", ","]:
        raise AssertionError(f"the tokenizer's ids are not the ones this file names: pad {tokenizer.pad_token_id}, eos {tokenizer.eos_token_id}, {tokenizer.convert_ids_to_tokens(list(ALSO_STOP))}")
    model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True, dtype=torch.float32)
    model = model.to(DEVICE).eval()
    text = "".join(pq.read_table(WIKITEXT).to_pydict()["text"])
    pieces = [piece.strip() for line in text.split("\n") for piece in line.split(" . ")]
    plain = dict.fromkeys(s for s in pieces if re.fullmatch("[A-Za-z ,]+", s) and WORDS[0] <= len(s.split()) <= WORDS[1])
    sentences = [s for i, s in enumerate(plain) if i not in SKIP][: GROUPS * BATCH]
    if len(sentences) != GROUPS * BATCH:
        raise AssertionError(f"the text has {len(sentences)} such sentences; {GROUPS * BATCH} are needed")
    ids = tokenizer([PREFIX + s.replace(" ,", ",") + "." for s in sentences])["input_ids"]
    groups = [ids[i:i + BATCH] for i in range(0, GROUPS * BATCH, BATCH)]
    return model, groups, torch.tensor([EOS], device=DEVICE), PAD


def prompts_of(group, rows=BATCH, length=None):
    """A batch of prompts, as a tokenizer's `padding=True` gives it: (input_ids, attention_mask) of the first ROWS
    prompts of GROUP, padded behind to the longest of them, in tensors of their own. With LENGTH no prompt is longer
    than LENGTH tokens (cut as `truncation=True, max_length=LENGTH` cuts: its last token stays the end of the
    sequence)."""
    if rows > len(group) or length is not None and length < 2:
        raise ValueError(f"a group has {len(group)} prompts, and a prompt is cut to 2 tokens at least; asked for {rows} of {length}")
    ids = [p if length is None or len(p) <= length else p[: length - 1] + p[-1:] for p in group[:rows]]
    width = max(len(p) for p in ids)
    input_ids = torch.tensor([p + [PAD] * (width - len(p)) for p in ids], device=DEVICE)
    attention_mask = torch.tensor([[1] * len(p) + [0] * (width - len(p)) for p in ids], device=DEVICE)
    return input_ids, attention_mask


def generator_for(model, stop, pad):
    """The stock program over MODEL with the benchmark's settings; the stop ids are a tensor of its own, so that
    what is done to one generator's `stop_ids` in place is not done to another's."""
    import stock

    return stock.Greedy(model, stop.clone(), NEW, pad)


def reference(eager, prompts):
    """Eager's answer for one batch: what the generator EAGER returns for PROMPTS (input_ids, attention_mask), with
    the margin of every decision it made (the logit of the most likely token over the second's, read from the
    model's own outputs while the generator runs; inf where a sequence had already ended) and, per sequence, the
    step of its first near-tie (its length where it had none). `new_tokens` is what a call with this batch counts
    for."""
    seen = []
    hook = eager.model.register_forward_hook(lambda module, args, out: seen.append(out.logits[:, -1].topk(2).values))
    try:
        tokens, lengths = eager(*prompts)
    finally:
        hook.remove()
    if len(seen) != int(lengths.max()):
        raise AssertionError(f"the model was called for {len(seen)} steps; the longest sequence got {int(lengths.max())} tokens")
    margins = torch.full(tokens.shape, float("inf"), device=tokens.device)
    for step, top in enumerate(seen):
        running = lengths > step  # the sequences that got a token at this step
        margins[running, step] = (top[:, 0] - top[:, 1]).float()[running]
    near = margins < TIE
    first_tie = torch.minimum((~near).long().cumprod(1).sum(1), lengths)  # the steps in front of the first near-tie
    return {"tokens": tokens, "lengths": lengths, "margins": margins, "first_tie": first_tie, "new_tokens": int(lengths.sum())}


def judge(result, ref):
    """RESULT (what a callable returned for a batch: tokens, lengths) against eager's reference REF by the rule."""
    want, count, first_tie = ref["tokens"], ref["lengths"], ref["first_tie"]
    sequences, near = want.shape[0], int((first_tie < count).sum())
    verdict = {"ok": False, "sequences": sequences, "right": 0, "whole": 0, "with_a_near_tie": near}
    if not isinstance(result, (tuple, list)) or len(result) != 2 or not all(isinstance(t, torch.Tensor) for t in result):
        return dict(verdict, why=f"the result is no pair of tensors: {type(result).__name__}")
    tokens, lengths = (t.to(want.device) for t in result)
    if tokens.shape != want.shape or lengths.shape != count.shape:
        return dict(verdict, why=f"tokens {tuple(tokens.shape)}, lengths {tuple(lengths.shape)}; eager's are {tuple(want.shape)}, {tuple(count.shape)}")
    same = tokens == want
    steps = torch.arange(want.shape[1], device=want.device)
    before = (same | (steps[None, :] >= first_tie[:, None])).all(1)  # eager's tokens at every step before its first near-tie
    right = before & ((lengths == count) | (first_tie < count))
    whole = same.all(1) & (lengths == count)
    verdict.update(right=int(right.sum()), whole=int(whole.sum()))
    verdict["ok"] = bool(verdict["right"] == sequences and verdict["whole"] >= NEEDED * sequences)
    return verdict


def changed(was, now):
    """On how many sequences eager's answer moved between two references (or results: anything with "tokens" and
    "lengths"): another length, or another token in a column both have (the padding too)."""
    width = min(was["tokens"].shape[1], now["tokens"].shape[1])
    moved = (was["lengths"] != now["lengths"]) | (was["tokens"][:, :width] != now["tokens"][:, :width]).any(1)
    return int(moved.sum())


def load_config(path):
    """The module of a configuration file: it has build(model, example_inputs, generator)."""
    spec = importlib.util.spec_from_file_location("hill_config", path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config
