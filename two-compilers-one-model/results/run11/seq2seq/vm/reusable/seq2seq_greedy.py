"""Greedy decoding with early exit for an encoder-decoder model of the transformers library, as a loop over
tensors of fixed size.

``Greedy(follow=generator)`` is called like the loop it stands for (``generator(input_ids, attention_mask)``: the
prompts go through the encoder once; then the decoder makes one token per sequence and step, the most likely one,
with the model's key-value cache; a sequence that produces a stop token has ended, the padding stands behind its
last token and it stays in the batch; the loop ends when every sequence has ended or after ``max_new_tokens``)
and returns what that loop returns: the new tokens of every sequence and how many each got. ``model``,
``stop_ids``, ``max_new_tokens`` and ``pad_id`` are read from ``generator`` on every call, and every weight and
attribute of the model is read by the model's own code when it runs: the model's ``forward`` and its encoder are
called as the stock loop calls them, with the library's own static cache (``transformers.StaticCache`` inside an
``EncoderDecoderCache``) in the place of the cache that grows.

What is different is the layout, so that a compiler sees the same shapes at every step and for every batch of a
bucket:

- the batch and the prompts' width are padded up to buckets (padding rows never run and are not handed out; the
  padding positions of a prompt are masked by the attention mask, as a tokenizer's own padding is);
- the decoder's cache has a fixed number of slots and is written in place (the library's ``StaticCache``: the
  model masks the slots that are not written yet); the cross-attention's keys and values are made by the first
  step, as in the stock loop, into tensors that stay where they are;
- the loop's state (the tokens chosen, the lengths, which rows run, the step) lives in tensors written in place;
- ``steps_per_run`` steps are one call of the step function, and how many rows still run is read once behind
  them: the steps behind the last row's end write the padding where the padding already stands (the state has
  ``steps_per_run`` slots and columns more than new tokens for them).

Where the layout does not apply (a model in training mode or without static-cache support, gradients or autocast
enabled, stop tokens that are no 1-D int64 tensor of the prompts' device, a bucket's tensors in use by another
call) the loop runs as it is written: ``generator(input_ids, attention_mask)``. ``report()`` says how often.

A FAMILY is what the driver asks of a kind of model: ``refuses(model)`` (a reason, or None), ``state(model, st)``
(its cache, into the bucket's state), ``start(model, st)`` (a call begins), ``encode(model, st)`` (the prompts
through the encoder and whatever is made once a call) and ``logits(model, st)`` (a step: the logits of the next
token for the tokens chosen last). ``Forward`` is the family of every encoder-decoder model of the library with
static-cache support: the model's own ``forward``, through all of its wrappers. ``T5Plain`` is the same step for
the T5 classes as one function over the model's own submodules (the plain forward: the same layers in the same
order, every weight and attribute read where it is when the step runs, without the output classes, decorators
and cache objects between them, which a compiler cannot see through); it refuses, and ``Forward`` is asked,
where the model is of another class, one of the modules it does not call has a hook, or the attention is not the
library's ``sdpa`` one.
"""
import torch


__all__ = ["Greedy", "HOST"]


def _round_up(n, bucket):
    return max(bucket, -(-n // bucket) * bucket)


class _State:
    """The tensors of one bucket of sizes: the padded inputs, the loop's state and the cache."""

    def __init__(self, family, model, rows, width, slots, stops, device, mask_dtype, running_rows=None):
        long = {"dtype": torch.long, "device": device}
        self.rows, self.width, self.slots, self.stops = rows, width, slots, stops
        self.ids = torch.zeros(rows, width, **long)
        self.mask = torch.zeros(rows, width, dtype=mask_dtype, device=device)
        self.stop_ids = torch.full((stops,), -1, **long)
        self.tokens = torch.zeros(rows, slots, **long)
        self.lengths = torch.zeros(rows, **long)
        self.running = torch.zeros(rows, dtype=torch.bool, device=device)
        self.token = torch.zeros(rows, 1, **long)  # the decoder's next input
        self.step = torch.zeros(1, **long)  # how many tokens have been chosen
        self.limit = torch.zeros((), **long)  # how many may be
        self.pad = torch.zeros((), **long)
        self.row_index = torch.arange(rows, device=device)
        self.slot_index = torch.arange(slots, device=device)
        self.ready = torch.ones((), dtype=torch.bool)  # a tensor of the host that is always True
        self.busy = False
        family.state(model, self)
        if running_rows == "mask" and rows <= 16:
            # Which rows run, declared to the kernels of torch.vm.library.rows: the loop reads a row of the next
            # input and of the family's cache only while the row runs (or after writing it).
            from torch.vm.library import rows as rows_library

            rows_library.declare(self.running, unread=(self.token, *family.unread(self)))


class Forward:
    """The family of every encoder-decoder model of the library with static-cache support: the model's own
    forward, as the stock loop calls it, with ``transformers.StaticCache`` for the self-attention (as many slots
    as new tokens) and for the cross-attention (as many as the prompts are wide)."""

    def refuses(self, model):
        config = getattr(model, "config", None)
        if not getattr(config, "is_encoder_decoder", False) or not getattr(model, "_can_compile_fullgraph", False):
            return "the model is no encoder-decoder with static-cache support"
        return None

    def state(self, model, st):
        from transformers.cache_utils import EncoderDecoderCache, StaticCache

        config = model.config
        st.cache = EncoderDecoderCache(
            StaticCache(config, max_cache_len=st.slots), StaticCache(config, max_cache_len=st.width)
        )
        st.counters = None  # the cache layers' lengths, once the layers have their tensors
        st.encoded = None  # the encoder's output object, with a tensor that stays where it is

    def unread(self, st):
        return ()

    def start(self, model, st):
        cache = st.cache
        if st.counters is None:
            layers = (*cache.self_attention_cache.layers, *cache.cross_attention_cache.layers)
            if all(layer.is_initialized for layer in layers):
                st.counters = [layer.cumulative_length for layer in layers]
        if st.counters is not None:
            for counter in st.counters:
                counter.zero_()
        for layer in cache.is_updated:
            cache.is_updated[layer] = False  # the first step makes the cross-attention's keys and values

    def encode(self, model, st):
        encoded = model.get_encoder()(input_ids=st.ids, attention_mask=st.mask)
        if st.encoded is None:
            st.encoded = encoded
        else:
            st.encoded[0].copy_(encoded[0])

    def logits(self, model, st):
        out = model(
            encoder_outputs=st.encoded,
            attention_mask=st.mask,
            decoder_input_ids=st.token,
            past_key_values=st.cache,
            use_cache=True,
        )
        return out.logits[:, -1]


def _hooked(module):
    return bool(module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks)


class T5Plain:
    """The decode step of the T5 classes of the library as one function over the model's own submodules: what
    ``T5ForConditionalGeneration.forward`` computes for one new position with a cache, written without the
    output classes, the decorators and the cache objects. The self-attention's keys and values are tensors of
    fixed size written in place at the step's slot (the slots behind it are masked, as the library's static
    cache masks them); the cross-attention's are made once a call from the encoder's output."""

    def refuses(self, model):
        try:
            from transformers.models.t5 import modeling_t5 as t5
        except ImportError:
            return "the T5 classes are not there"
        if type(model) is not t5.T5ForConditionalGeneration or type(model.forward) is not type(self.refuses):
            return "the model is no T5ForConditionalGeneration"
        decoder, encoder, config = model.decoder, model.encoder, model.config
        if type(decoder) is not t5.T5Stack or not decoder.is_decoder or model.get_encoder() is not encoder:
            return "the decoder is no T5Stack"
        if type(encoder) is not t5.T5Stack or encoder.is_decoder or getattr(encoder.config, "_attn_implementation", None) != "sdpa":
            return "the encoder is no T5Stack"
        if _hooked(encoder):
            return "a module the plain step does not call has a hook"
        for block in encoder.block:
            layers = block.layer
            if type(block) is not t5.T5Block or len(layers) != 2 or type(layers[0]) is not t5.T5LayerSelfAttention:
                return "an encoder block is no T5Block of self-attention and feed-forward"
            own = layers[0].SelfAttention
            if type(own) is not t5.T5Attention or own.is_decoder:
                return "an attention is no T5Attention"
            if _hooked(block) or _hooked(layers[0]) or _hooked(own):
                return "a module the plain step does not call has a hook"
        if getattr(config, "_attn_implementation", None) != "sdpa" or getattr(decoder.config, "_attn_implementation", None) != "sdpa":
            return "the attention is not the library's sdpa one"
        if model.lm_head.weight.dtype == torch.float16:
            return "float16 (the blocks clamp)"
        if _hooked(model) or _hooked(decoder) or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
            return "a module the plain step does not call has a hook"
        for block in decoder.block:
            layers = block.layer
            if type(block) is not t5.T5Block or len(layers) != 3 or type(layers[0]) is not t5.T5LayerSelfAttention or type(layers[1]) is not t5.T5LayerCrossAttention:
                return "a block is no T5Block of self-attention, cross-attention and feed-forward"
            own, cross = layers[0].SelfAttention, layers[1].EncDecAttention
            if type(own) is not t5.T5Attention or type(cross) is not t5.T5Attention or cross.has_relative_attention_bias:
                return "an attention is no T5Attention"
            if _hooked(block) or _hooked(layers[0]) or _hooked(layers[1]) or _hooked(own) or _hooked(cross):
                return "a module the plain step does not call has a hook"
        return None

    def state(self, model, st):
        device, dtype = st.ids.device, model.lm_head.weight.dtype
        st.own_keys, st.own_values, st.cross_keys, st.cross_values = [], [], [], []
        for block in model.decoder.block:
            own, cross = block.layer[0].SelfAttention, block.layer[1].EncDecAttention
            st.own_keys.append(torch.zeros(st.rows, own.n_heads, st.slots, own.key_value_proj_dim, dtype=dtype, device=device))
            st.own_values.append(torch.zeros(st.rows, own.n_heads, st.slots, own.key_value_proj_dim, dtype=dtype, device=device))
            st.cross_keys.append(torch.zeros(st.rows, cross.n_heads, st.width, cross.key_value_proj_dim, dtype=dtype, device=device))
            st.cross_values.append(torch.zeros(st.rows, cross.n_heads, st.width, cross.key_value_proj_dim, dtype=dtype, device=device))
        st.lowest = torch.finfo(dtype).min  # what the library puts where a position is not attended to
        st.cross_mask = torch.zeros(st.rows, 1, 1, st.width, dtype=dtype, device=device)
        st.dtype = dtype

    def unread(self, st):
        return (*st.own_keys, *st.own_values)

    def start(self, model, st):
        pass

    def encode(self, model, st):
        # The encoder, as T5Stack.forward computes it for prompts with their attention mask.
        encoder, rows, width = model.encoder, st.rows, st.width
        attend = torch.nn.functional.scaled_dot_product_attention
        hidden = encoder.dropout(encoder.embed_tokens(st.ids))
        sees = st.mask.to(torch.bool)[:, None, None, :]
        bias = None
        for block in encoder.block:
            layer = block.layer[0]
            attention = layer.SelfAttention
            shape = (rows, width, attention.n_heads, attention.key_value_proj_dim)
            normed = layer.layer_norm(hidden)
            query = attention.q(normed).view(shape).transpose(1, 2)
            keys = attention.k(normed).view(shape).transpose(1, 2)
            values = attention.v(normed).view(shape).transpose(1, 2)
            if bias is None:
                # The first block's relative position bias, shared by the blocks behind; a padding position is
                # not attended to.
                if attention.has_relative_attention_bias:
                    bias = attention.compute_bias(width, width, device=query.device, past_seen_tokens=0)
                else:
                    bias = torch.zeros((1, attention.n_heads, width, width), device=query.device, dtype=query.dtype)
                bias = torch.where(sees, bias, st.lowest)
            out = attend(query, keys, values, attn_mask=bias, dropout_p=0.0, scale=attention.scaling, is_causal=False)
            out = out.transpose(1, 2).contiguous().reshape(rows, width, -1)
            hidden = hidden + layer.dropout(attention.o(out))
            hidden = block.layer[-1](hidden)
        encoded = encoder.dropout(encoder.final_layer_norm(hidden))
        # The cross-attention's keys and values, which the stock loop's first step makes.
        for i, block in enumerate(model.decoder.block):
            attention = block.layer[1].EncDecAttention
            shape = (st.rows, st.width, attention.n_heads, attention.key_value_proj_dim)
            st.cross_keys[i].copy_(attention.k(encoded).view(shape).transpose(1, 2))
            st.cross_values[i].copy_(attention.v(encoded).view(shape).transpose(1, 2))
        # The library's mask of the encoder's padding, with the (absent) position bias of a cross-attention.
        st.cross_mask.zero_().masked_fill_(sees.logical_not(), st.lowest)

    def logits(self, model, st):
        decoder, rows, position = model.decoder, st.rows, st.step
        attend = torch.nn.functional.scaled_dot_product_attention
        hidden = decoder.dropout(decoder.embed_tokens(st.token))
        bias = None
        for i, block in enumerate(decoder.block):
            layer = block.layer[0]
            attention = layer.SelfAttention
            shape = (rows, 1, attention.n_heads, attention.key_value_proj_dim)
            normed = layer.layer_norm(hidden)
            query = attention.q(normed).view(shape).transpose(1, 2)
            keys, values = st.own_keys[i], st.own_values[i]
            keys.index_copy_(2, position, attention.k(normed).view(shape).transpose(1, 2))
            values.index_copy_(2, position, attention.v(normed).view(shape).transpose(1, 2))
            if bias is None:
                # The first block's relative position bias, for this position over the slots; the slots behind
                # it are not attended to. The blocks behind share it.
                if attention.has_relative_attention_bias:
                    bias = attention.compute_bias(1, st.slots, device=query.device, past_seen_tokens=position)
                else:
                    bias = torch.zeros((1, attention.n_heads, 1, st.slots), device=query.device, dtype=query.dtype)
                sees = (st.slot_index <= position)[None, None, None, :]
                bias = torch.where(sees, bias, st.lowest)
            out = attend(query, keys, values, attn_mask=bias, dropout_p=0.0, scale=attention.scaling, is_causal=False)
            out = out.transpose(1, 2).contiguous().reshape(rows, 1, -1)
            hidden = hidden + layer.dropout(attention.o(out))
            layer = block.layer[1]
            attention = layer.EncDecAttention
            shape = (rows, 1, attention.n_heads, attention.key_value_proj_dim)
            query = attention.q(layer.layer_norm(hidden)).view(shape).transpose(1, 2)
            out = attend(query, st.cross_keys[i], st.cross_values[i], attn_mask=st.cross_mask, dropout_p=0.0, scale=attention.scaling, is_causal=False)
            out = out.transpose(1, 2).contiguous().reshape(rows, 1, -1)
            hidden = hidden + layer.dropout(attention.o(out))
            hidden = block.layer[-1](hidden)
        hidden = decoder.dropout(decoder.final_layer_norm(hidden))
        if model.config.scale_decoder_outputs:
            hidden = hidden * (model.model_dim**-0.5)
        return model.lm_head(hidden)[:, -1]


def _encode(family, model, st):
    """The prompts through the encoder, and what a family makes once a call."""
    family.encode(model, st)
    return st.limit >= 0


def _step(family, model, st):
    """One step of the stock loop on the state's tensors: the logits of the next token for the tokens chosen
    last, the most likely one, and the loop's bookkeeping."""
    best = family.logits(model, st).argmax(-1)
    chosen = torch.where(st.running, best, st.pad)[:, None]  # a row that has ended gets the padding
    st.tokens.index_copy_(1, st.step, chosen)
    st.lengths.add_(st.running)
    st.step.add_(1)
    # torch.isin(chosen, stop_ids), with sizes that do not come from the data.
    stopped = (chosen == st.stop_ids[None, :]).any(1)
    st.running.logical_and_(stopped.logical_not_()).logical_and_(st.step < st.limit)
    st.token.copy_(chosen)


def _load(st, input_ids, attention_mask, stop_ids, pad, new, start):
    """The caller's tensors and the generator's settings into the bucket's tensors: padding positions are masked,
    and a padding row is a prompt of one position that never runs."""
    rows, width = input_ids.shape
    st.ids.zero_()
    st.mask.zero_()
    st.ids[:rows, :width] = input_ids
    st.mask[:rows, :width] = attention_mask
    if rows < st.rows:
        st.mask[rows:, 0] = 1
    st.stop_ids.fill_(-1)
    st.stop_ids[: stop_ids.shape[0]] = stop_ids
    st.tokens.fill_(pad)
    st.pad.fill_(pad)
    st.lengths.zero_()
    st.step.zero_()
    st.limit.fill_(new)
    torch.lt(st.row_index, rows, out=st.running)
    st.token.fill_(start)


def _results(st, rows, new):
    """The caller's own tensors: the rows and steps of this call out of the bucket's."""
    return st.tokens[:rows, :new].clone(), st.lengths[:rows].clone()


HOST = (_load, _results)
"""The two functions whose tensors have the caller's sizes (a dozen small operators a call). A compiler that
traces them makes another graph for every batch size, prompt width and setting it meets, and each is traced at
the first call that brings it: ``torch.vm.passes.Skip(*HOST)`` in front of a pass list leaves them as written."""


def _steps(family, model, st, count):
    """COUNT steps; how many rows still run behind them."""
    for _ in range(count):
        _step(family, model, st)
    return st.running.sum()


class Greedy:
    """See the module. ``steps_per_run``: decode steps per call of the step function (the exit is read behind
    each call); ``tail_steps`` and ``tail_rows``: once at most ``tail_rows`` rows still run (and one has
    ended), a call of the step function makes ``tail_steps`` steps (0: no such calls), so the steps made behind
    the last row's end are fewer; ``running_rows="mask"``: the state's tensor of the rows that run is declared to
    ``torch.vm.library.rows``, whose kernels (``rows.Kernels`` in the pass list) leave the other rows out; ``width_floor``: the least
    width of a bucket (narrower prompts are padded to it: a width no call has brought before costs a new bucket's
    tensors and a compiler's work on them, so the narrow ones share one); ``row_bucket``, ``width_bucket``, ``new_bucket``, ``stop_bucket``: batch sizes, prompt widths,
    numbers of new tokens and of stop tokens are padded up to multiples of these."""

    def __init__(self, follow, steps_per_run=8, row_bucket=16, width_bucket=64, new_bucket=64, stop_bucket=16, families=None, running_rows=None, tail_steps=0, tail_rows=0, width_floor=0):
        for name, value in (("steps_per_run", steps_per_run), ("row_bucket", row_bucket), ("width_bucket", width_bucket), ("new_bucket", new_bucket), ("stop_bucket", stop_bucket), ("width_floor", width_floor or 1)):
            if type(value) is not int or not 1 <= value <= 4096:
                raise ValueError(f"{name} is a whole number from 1 to 4096; got {value!r}")
        if type(tail_steps) is not int or not 0 <= tail_steps <= steps_per_run:
            raise ValueError(f"tail_steps is a whole number from 0 to steps_per_run; got {tail_steps!r}")
        if type(tail_rows) is not int or not 0 <= tail_rows <= 4096:
            raise ValueError(f"tail_rows is a whole number from 0 to 4096; got {tail_rows!r}")
        self.tail_steps, self.tail_rows = tail_steps, tail_rows
        if running_rows not in (None, "mask"):
            raise ValueError(f"running_rows is None or 'mask'; got {running_rows!r}")
        self.follow, self.running_rows = follow, running_rows
        # Asked in turn: the first that does not refuse the model decodes.
        self.families = (T5Plain(), Forward()) if families is None else tuple(families)
        self.steps_per_run, self.row_bucket, self.width_bucket = steps_per_run, row_bucket, width_bucket
        self.new_bucket, self.stop_bucket, self.width_floor = new_bucket, stop_bucket, width_floor
        self._states = {}
        self._counts = {"calls": 0, "as_written": 0}
        self._why = {}

    def report(self):
        return {**self._counts, "why_as_written": dict(self._why), "buckets": len(self._states)}

    def _refuses(self, model, input_ids, attention_mask, stop_ids, new):
        if getattr(model, "training", True):
            return "the model is in training mode"
        if torch.is_grad_enabled():
            return "gradients are enabled"
        if torch.is_autocast_enabled(input_ids.device.type):
            return "autocast is enabled"
        if not isinstance(stop_ids, torch.Tensor) or stop_ids.dim() != 1 or stop_ids.dtype != torch.long or stop_ids.device != input_ids.device:
            return "the stop tokens are no 1-D int64 tensor of the prompts' device"
        if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
            return "the prompts and their mask are no two tensors of one shape and device"
        if input_ids.dtype != torch.long or attention_mask.dtype not in (torch.long, torch.bool, torch.int32):
            return "the prompts or their mask have another dtype"
        if type(new) is not int or new < 1 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            return "nothing to decode"
        return None

    def _as_written(self, input_ids, attention_mask, why):
        self._counts["as_written"] += 1
        self._why[why] = self._why.get(why, 0) + 1
        return self.follow(input_ids, attention_mask)

    def __call__(self, input_ids, attention_mask):
        g = self.follow
        model, stop_ids, new = g.model, g.stop_ids, g.max_new_tokens
        self._counts["calls"] += 1
        why = self._refuses(model, input_ids, attention_mask, stop_ids, new)
        family = None
        if why is None:
            for family in self.families:
                why = family.refuses(model)
                if why is None:
                    break
        if why is not None:
            return self._as_written(input_ids, attention_mask, why)
        name = type(family).__name__
        self._counts[name] = self._counts.get(name, 0) + 1
        key = (
            family,
            _round_up(input_ids.shape[0], self.row_bucket),
            max(_round_up(input_ids.shape[1], self.width_bucket), self.width_floor),
            # A call of the step function that begins in front of the last token may end steps_per_run - 1
            # steps behind it: those steps write the padding into slots and columns of their own.
            _round_up(new, self.new_bucket) + self.steps_per_run,
            _round_up(stop_ids.shape[0], self.stop_bucket),
            input_ids.device,
            attention_mask.dtype,
            model,
        )
        st = self._states.get(key)
        if st is None:
            st = self._states[key] = _State(family, model, *key[1:7], running_rows=self.running_rows)
        if st.busy:
            return self._as_written(input_ids, attention_mask, "the bucket's tensors are in use")
        st.busy = True
        try:
            return self._decode(family, st, g, model, input_ids, attention_mask, stop_ids, new)
        finally:
            st.busy = False

    def _decode(self, family, st, g, model, input_ids, attention_mask, stop_ids, new):
        rows = input_ids.shape[0]
        _load(st, input_ids, attention_mask, stop_ids, g.pad_id, new, model.config.decoder_start_token_id)
        family.start(model, st)
        # What follows has the same shapes for every call of the bucket.
        self._encoder(family, model, st)
        made, left = 0, rows  # the steps queued so far; how many rows still run (at most)
        while made < new and left:
            if self.tail_steps and left <= self.tail_rows and left < rows:
                # Few rows are left: the exit is read more often, so that fewer steps are made for nobody.
                left = self._tail(family, model, st)
                made += self.tail_steps
            else:
                left = self._more(family, model, st)
                made += self.steps_per_run
        return _results(st, rows, new)

    def _encoder(self, family, model, st):
        """The encoder, from a frame of its own, not waited for. The read at its end (of a tensor of the host)
        keeps this call out of what a compiler makes of the caller's frames, whose numbers (the batch, the
        prompts' width) differ from call to call."""
        _encode(family, model, st)
        return bool(st.ready)

    def _more(self, family, model, st):
        """The next steps; how many rows still run behind them (the read keeps this call out of what a compiler
        makes of the caller's frames)."""
        return int(_steps(family, model, st, self.steps_per_run))

    def _tail(self, family, model, st):
        """``_more`` with the steps of a tail, from a frame and a call of its own."""
        return int(_steps(family, model, st, self.tail_steps))
