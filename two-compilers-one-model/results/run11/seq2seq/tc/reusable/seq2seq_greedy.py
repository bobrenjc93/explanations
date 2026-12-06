"""Greedy decoding with early exit for an encoder-decoder model of the transformers library, laid out so that
torch.compile gets graphs of fixed shapes.

    loop = GreedySeq2Seq(generator, compile_fn, fallback)
    tokens, lengths = loop(input_ids, attention_mask)

GENERATOR is an object like the usual hand-written greedy loop: it has `model` (an encoder-decoder model with a
language-model head), `stop_ids` (a tensor of token ids), `max_new_tokens` and `pad_id`, and calling it runs the
encoder once and then the decoder one token at a time with the model's key-value cache until every sequence has
produced a stop token. GreedySeq2Seq returns what GENERATOR returns: the new tokens [batch, max_new_tokens] with
pad_id behind a sequence's last token, and how many tokens each sequence got [batch]. All four attributes are read
from the generator at every call, and the model is called as it is (its own forward, traced by torch.compile with
all of its guards), so whatever the caller does to the model or the generator is followed.

What is different is the layout of the work:
- the encoder (with the loop's state before the first step) is a graph of its own, and so is the first step (the
  one that fills the cross-attention's cache): the host prepares the first step while the device runs the encoder;
- the cache is the library's StaticCache (fixed size, written by position) in place of the cache that grows by one
  token a step, so every decoding step has the same shapes and is ONE compiled graph for all steps;
- the batch is padded to a multiple of ROWS prompts and the prompts to a multiple of WIDTH tokens (with the
  attention mask 0 on what was added, which is how a batch of prompts of mixed lengths is padded anyway), so that
  batches of other sizes and prompts of other lengths run the same graphs;
- sequences that have ended stay in the batch and are masked (as in the stock loop), and so are the steps past
  max_new_tokens: a graph call makes STEPS decoding steps, and the loop reads from the device only once per graph
  call whether any sequence still runs (with AHEAD one call late, while the next call is already running);
- the loop's state (the last tokens, which rows run, the tokens of every step, the lengths, the step's number, the
  stop set, pad_id, max_new_tokens) lives in tensors at static addresses, so that a graph under CUDA graphs has
  no input to copy and may write its state in place; the result is cloned out of them at the end of a call and
  belongs to the caller.

Whatever this layout does not cover goes to FALLBACK (the stock loop, compiled as it is written): a model that
does not declare `_can_compile_fullgraph` or is no encoder-decoder, a call with gradients enabled, inputs that
are not a [batch, length] pair of an integer tensor and its mask on the model's CUDA device, settings of other
types than the usual ones. While any module of the model has a hook, the generator itself is called, uncompiled
(a hook would see the masked steps past the exit as calls, and a compiled function does not notice a hook that
is registered later); the same while a module that normalizes over the batch is training (rows are added to the
batch). A prompt is not padded past the number of positions the model's configuration names. `loop.fallbacks` counts them by reason."""
import collections
import threading
import types

import torch

__all__ = ["GreedySeq2Seq"]


def _round_up(n, multiple):
    return -(-n // multiple) * multiple


def _own_code(fn):
    """FN with a code object of its own, so that the functions of two buckets do not share one list of compiled
    entries (Dynamo keeps them per code object and tries them in order)."""
    return types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)


def _static(t):
    torch._dynamo.mark_static_address(t, guard=True)
    return t


class _Bucket:
    """The state and the three compiled functions of one (model, rows, width, mask dtype, capacity, stop capacity)."""

    def __init__(self, model, rows, width, mask_dtype, capacity, stop_capacity, steps, device, compile_fn):
        from transformers.cache_utils import EncoderDecoderCache, StaticCache

        self.model, self.rows, self.width, self.capacity, self.steps = model, rows, width, capacity, steps
        long = {"dtype": torch.long, "device": device}
        ids = _static(torch.zeros((rows, width), **long))
        mask = torch.zeros((rows, width), dtype=mask_dtype, device=device)
        mask[:, 0] = 1
        _static(mask)
        token = _static(torch.zeros((rows, 1), **long))
        tokens = _static(torch.zeros((rows, capacity), **long))
        lengths = _static(torch.zeros(rows, **long))
        running = _static(torch.zeros(rows, dtype=torch.bool, device=device))
        any_running = _static(torch.zeros((), dtype=torch.bool, device=device))
        step = _static(torch.zeros((), **long))
        limit = _static(torch.zeros((), **long))
        pad = _static(torch.zeros((), **long))
        start = _static(torch.zeros((), **long))
        valid_rows = _static(torch.zeros((), **long))
        stop = _static(torch.full((stop_capacity,), -1, **long))
        row_index = _static(torch.arange(rows, **long))
        self.ids, self.mask, self.tokens, self.lengths, self.any_running = ids, mask, tokens, lengths, any_running
        self.limit, self.pad, self.start, self.valid_rows, self.stop = limit, pad, start, valid_rows, stop
        self.shape = self.stop_count = self.limit_value = self.pad_value = self.start_value = self.rows_value = None
        # for the loop that launches ahead: two places on the host for "does a row still run", and when each is there
        self.host_flags = [torch.zeros(1, dtype=torch.bool).pin_memory() for _ in range(2)]
        self.events = [torch.cuda.Event() for _ in range(2)]

        # One pass as written, uncompiled: it tells the encoder's output (its type, shape and dtype) and lets the
        # cache allocate its layers (the library does that at a layer's first update and marks them static).
        encoded = model.get_encoder()(input_ids=ids, attention_mask=mask)
        if not hasattr(encoded, "last_hidden_state") or len(encoded.to_tuple()) != 1:
            raise NotImplementedError("the encoder returns more than its last hidden state")
        hidden = _static(torch.zeros_like(encoded.last_hidden_state))
        encoded = type(encoded)(last_hidden_state=hidden)
        cache = EncoderDecoderCache(StaticCache(config=model.config, max_cache_len=capacity), StaticCache(config=model.config, max_cache_len=width))
        out = model(encoder_outputs=encoded, attention_mask=mask, decoder_input_ids=token, past_key_values=cache, use_cache=True)
        layers = list(cache.self_attention_cache.layers) + list(cache.cross_attention_cache.layers)
        if out.past_key_values is not cache or not all(getattr(layer, "is_initialized", False) and isinstance(getattr(layer, "cumulative_length", None), torch.Tensor) for layer in layers):
            raise NotImplementedError("the model does not use the static cache it was given")
        cache.reset()

        def one_step():
            out = model(encoder_outputs=encoded, attention_mask=mask, decoder_input_ids=token, past_key_values=cache, use_cache=True)
            chosen = out.logits[:, -1].argmax(-1)
            active = running & (step < limit)  # a row that has ended, and every row past max_new_tokens, is masked
            chosen = torch.where(active, chosen, pad)
            tokens.index_copy_(1, step.reshape(1), chosen[:, None])
            lengths.add_(active)
            running.copy_(active & ~(chosen[:, None] == stop[None, :]).any(1))
            token.copy_(chosen[:, None])
            step.add_(1)

        def encode():
            """The encoder once, and the loop's state as it is before the first step."""
            hidden.copy_(model.get_encoder()(input_ids=ids, attention_mask=mask)[0])
            cache.reset()
            tokens.copy_(pad.expand(rows, capacity))
            lengths.zero_()
            running.copy_(row_index < valid_rows)
            token.copy_(start.expand(rows, 1))
            step.zero_()

        def first():
            """The first decoding step: the one that fills the cache of the cross-attention."""
            one_step()
            any_running.copy_(running.any())

        def more():
            """STEPS decoding steps."""
            for _ in range(steps):
                one_step()
            any_running.copy_(running.any())

        self.encode, self.first, self.more = compile_fn(_own_code(encode)), compile_fn(_own_code(first)), compile_fn(_own_code(more))

    def warm(self, rounds=3):
        """Every graph of the bucket compiled, recorded and replayed (a CUDA graph is recorded at its second call),
        on the state as it is after __init__: no row is valid and max_new_tokens is 0, so every step is masked."""
        begin = torch.compiler.cudagraph_mark_step_begin
        for _ in range(rounds):
            for function in (self.encode, self.first, self.more):
                begin()
                function()
        self.shape = self.stop_count = self.limit_value = self.pad_value = self.start_value = self.rows_value = None


class GreedySeq2Seq:
    def __init__(self, generator, compile_fn, fallback, rows=16, width=64, steps=4, new_tokens=16, stops=64, ahead=False):
        """COMPILE_FN(function) -> callable compiles a function without arguments (torch.compile with the options
        of the configuration); FALLBACK(input_ids, attention_mask) is the loop as written. ROWS, WIDTH, NEW_TOKENS
        and STOPS are what the batch, the prompts' length, max_new_tokens and the number of stop ids are rounded up
        to; STEPS is how many decoding steps a graph call makes. AHEAD: the next graph call is launched before the
        loop knows whether the one before it left a sequence running, so that the device works while the host
        prepares a call (a call launched after the last sequence ended makes masked steps only)."""
        self.generator, self.compile_fn, self.fallback, self.ahead = generator, compile_fn, fallback, ahead
        self.rows, self.width, self.steps, self.new_tokens, self.stops = rows, width, steps, new_tokens, stops
        self.buckets, self.refused = {}, {}
        self.fallbacks = collections.Counter()
        self.lock = threading.RLock()

    def not_covered(self, model, stop_ids, max_new_tokens, pad_id, input_ids, attention_mask):
        """Why this call goes to the fallback (None: it does not)."""
        if torch.is_grad_enabled():
            return "gradients are enabled"
        if not (isinstance(input_ids, torch.Tensor) and isinstance(attention_mask, torch.Tensor)):
            return "the inputs are not two tensors"
        if input_ids.dim() != 2 or input_ids.dtype != torch.long or attention_mask.shape != input_ids.shape or min(input_ids.shape) < 1:
            return "the inputs are not [batch, length] token ids and their mask"
        if input_ids.device.type != "cuda" or attention_mask.device != input_ids.device:
            return "the inputs are not on one CUDA device"
        if attention_mask.dtype.is_complex or attention_mask.requires_grad or input_ids.is_inference() != attention_mask.is_inference():
            return "the mask's kind"
        if not isinstance(model, torch.nn.Module) or not getattr(model, "_can_compile_fullgraph", False):
            return "the model does not declare that it compiles with a static cache"
        config = getattr(model, "config", None)
        if not getattr(config, "is_encoder_decoder", False) or type(getattr(config, "decoder_start_token_id", None)) is not int:
            return "no encoder-decoder model with a decoder start token"
        if type(max_new_tokens) is not int or max_new_tokens < 1 or type(pad_id) is not int:
            return "max_new_tokens or pad_id is no int (or no step is asked for)"
        if not isinstance(stop_ids, torch.Tensor) or stop_ids.dtype != torch.long or stop_ids.device != input_ids.device or stop_ids.requires_grad:
            return "stop_ids is no tensor of token ids on the inputs' device"
        if getattr(model, "device", None) != input_ids.device:
            return "the model is on another device"
        return None

    def bucket_for(self, model, batch, length, mask_dtype, device, max_new_tokens, stop_count):
        rows, width = _round_up(batch, self.rows), _round_up(length, self.width)
        if width > _positions(model) >= length:
            width = length  # a model with a table of positions: no prompt is padded past its end
        stops = _round_up(max(stop_count, 1), self.stops)
        base = (id(model), rows, width, mask_dtype, device, stops)
        needed = _round_up(max_new_tokens, self.steps) + self.steps  # the steps a call can make, masked ones included
        have = self.buckets.get(base)
        if have is not None and have.capacity >= needed and have.model is model:
            return have
        if base in self.refused and self.refused[base][0] is model:
            return None
        with torch.inference_mode(False), torch.no_grad():
            try:
                bucket = _Bucket(model, rows, width, mask_dtype, _round_up(needed, self.new_tokens), stops, self.steps, device, self.compile_fn)
            except NotImplementedError as error:
                self.refused[base] = (model, str(error))
                return None
        self.buckets[base] = bucket
        return bucket

    def prepare(self, input_ids, attention_mask, widths=()):
        """Builds and warms, ahead of the calls, the graphs for batches of INPUT_IDS' size whose prompts are padded to
        WIDTHS tokens (and to INPUT_IDS' own length): a call with a batch of a size it has not met must not compile.
        Says how many buckets it warmed (0: the calls would go to the fallback)."""
        generator = self.generator
        model, stop_ids, max_new_tokens, pad_id = generator.model, generator.stop_ids, generator.max_new_tokens, generator.pad_id
        if self.not_covered(model, stop_ids, max_new_tokens, pad_id, input_ids, attention_mask) is not None:
            return 0
        warmed = 0
        with self.lock, torch.no_grad():
            for width in sorted({_round_up(w, self.width) for w in (*widths, input_ids.shape[1])}):
                bucket = self.bucket_for(model, input_ids.shape[0], width, attention_mask.dtype, input_ids.device, max_new_tokens, stop_ids.numel())
                if bucket is not None:
                    bucket.warm()
                    warmed += 1
        return warmed

    def __call__(self, input_ids, attention_mask):
        generator = self.generator
        model, stop_ids, max_new_tokens, pad_id = generator.model, generator.stop_ids, generator.max_new_tokens, generator.pad_id
        if _has_hooks(model):  # (a module that normalizes over the batch while it trains is treated like one)
            # A hook sees every call of its module: the masked steps past the exit would be calls the loop as written
            # does not make. And torch.compile at its defaults does not notice a hook that is registered after it
            # compiled a function. So with a hook anywhere in the model the generator runs as written, uncompiled.
            self.fallbacks["a module has hooks"] += 1
            return generator(input_ids, attention_mask)
        why = self.not_covered(model, stop_ids, max_new_tokens, pad_id, input_ids, attention_mask)
        if why is None:
            with self.lock:
                bucket = self.bucket_for(model, input_ids.shape[0], input_ids.shape[1], attention_mask.dtype, input_ids.device, max_new_tokens, stop_ids.numel())
                if bucket is not None:
                    return self.decode(bucket, model, stop_ids, max_new_tokens, pad_id, input_ids, attention_mask)
            why = "the model's encoder or cache is not the usual one"
        self.fallbacks[why] += 1
        return self.fallback(input_ids, attention_mask)

    def decode(self, b, model, stop_ids, max_new_tokens, pad_id, input_ids, attention_mask):
        batch, length = input_ids.shape
        if b.shape != (batch, length):  # what lies outside the prompts: mask 0 (a row that was added sees one token)
            b.mask.zero_()
            if batch < b.rows:
                b.mask[batch:, 0] = 1
            b.shape = (batch, length)
        b.ids[:batch, :length].copy_(input_ids)
        b.mask[:batch, :length].copy_(attention_mask)
        start = model.config.decoder_start_token_id
        if b.limit_value != max_new_tokens:
            b.limit.fill_(max_new_tokens)
            b.limit_value = max_new_tokens
        if b.pad_value != pad_id:
            b.pad.fill_(pad_id)
            b.pad_value = pad_id
        if b.start_value != start:
            b.start.fill_(start)
            b.start_value = start
        if b.rows_value != batch:
            b.valid_rows.fill_(batch)
            b.rows_value = batch
        begin = torch.compiler.cudagraph_mark_step_begin
        begin()  # no output of a graph is kept: the state is in the bucket's own tensors
        b.encode()
        count = stop_ids.numel()  # the stop set is read by the steps: written while the device runs the encoder
        if b.stop_count != count:
            b.stop.fill_(-1)  # no token is negative
            b.stop_count = count
        if count:
            b.stop[:count].copy_(stop_ids.reshape(-1))
        begin()
        b.first()  # launched while the device runs the encoder: the host's part of this call costs no time
        done = 1
        if not self.ahead:
            while done < max_new_tokens and bool(b.any_running):
                begin()
                b.more()
                done += b.steps
            return b.tokens[:batch, :max_new_tokens].clone(), b.lengths[:batch].clone()
        # Launching ahead. After every graph call its answer to "does a row still run" is sent to the host without
        # waiting (a copy into pinned memory, and an event behind it on the stream); the loop waits for the answer
        # of the call BEFORE the one it has just launched. What a call launched too late computes is masked: every
        # row has ended, so it writes pad_id where pad_id stands and adds nothing to the lengths.
        flags, events, known = b.host_flags, b.events, 0
        flags[0].copy_(b.any_running, non_blocking=True)
        events[0].record()
        while done < max_new_tokens:
            begin()
            b.more()
            done += b.steps
            flags[1 - known].copy_(b.any_running, non_blocking=True)
            events[1 - known].record()
            events[known].synchronize()
            if not flags[known].item():
                break
            known = 1 - known
        return b.tokens[:batch, :max_new_tokens].clone(), b.lengths[:batch].clone()


def _has_hooks(model):
    """Whether the generator has to run as written: a module of MODEL has a hook (or there is a global one), or a
    module takes statistics over the batch while it trains (rows added to the batch would enter them)."""
    from torch.nn.modules import module as M
    from torch.nn.modules.batchnorm import _BatchNorm

    if M._global_forward_hooks or M._global_forward_pre_hooks or M._global_backward_hooks or M._global_backward_pre_hooks:
        return True
    if not isinstance(model, torch.nn.Module):
        return False
    stack = [model]  # (model.modules() takes three times as long, in front of every call)
    while stack:
        m = stack.pop()
        if m is None:
            continue
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
            return True
        if m.training and isinstance(m, _BatchNorm):
            return True
        if m._modules:
            stack.extend(m._modules.values())
    return False


def _positions(model):
    """How many positions the model's configuration says a sequence can have (a table of position embeddings);
    a very large number where it names none."""
    config = getattr(model, "config", None)
    limits = [getattr(config, name, None) for name in ("max_position_embeddings", "max_source_positions", "n_positions")]
    limits = [n for n in limits if type(n) is int and n > 0]
    return min(limits) if limits else 1 << 62
