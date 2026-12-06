"""A lean way to replay a compiled graph as a CUDA graph: a CUDAGraphPolicy for Inductor.

    torch._inductor.config.cudagraph_policy = lean_cudagraph.LeanReplayPolicy()
    compiled = torch.compile(fn, options={"triton.cudagraphs": True})

Inductor's CUDA graph trees serve every program: outputs of one compiled graph that are alive while another one
runs, graphs that follow each other in one call, inputs that move. For that, every call ends the current path and
walks the tree from its root, checks the liveness of earlier outputs and rebuilds the output tensors. A decode step
that is ONE graph whose inputs all stay where they are needs none of it, and the walk is host time in front of the
launch.

LeanReplay keeps, per compiled function, a CUDA graph of its own for every set of addresses its static inputs were
seen at ("a recording"; at most MAX_RECORDINGS). A call

  1. checks that the static inputs are where the last recording saw them (one call into C++),
  2. copies the inputs that are not static into the recording's own tensors,
  3. replays, and returns new tensor objects over the recording's outputs.

The first call of a compiled function runs it plainly (what is set up lazily is set up outside a capture); the next
call with inputs at addresses not seen before records.

What is the caller's to know: the outputs live in the recording's memory, and the NEXT replay of the same recording
overwrites them (clone what is kept). If an output handed out by the last replay is still alive when the next call
comes, that call is served by Inductor's CUDA graph trees instead, which keep such outputs apart.

What goes to Inductor's CUDA graph trees altogether (they are built on the first such call): a graph with a
backward or with autograd, a graph that writes an input that is not static, an input that is not a tensor or not on
the graph's device, calls from another thread than the first call's (from then on for good), more recordings than
MAX_RECORDINGS.

For reusable.launch_ahead a recording can be launched BEFORE the call that takes it:
    replay.launch(recording)   replays if the launch can be taken back exactly (see `Recording.undoable`) and the
                               memory the recording reads and writes is still in place; the launch is then pending
    LeanReplay.__call__        with inputs where the pending recording saw them: takes the launch (no replay)
    any other LeanReplay call, or take_back()   the pending launch is undone first (reusable.undo_log)
and `watch()` collects which recording served the calls made inside it.
"""
import contextlib
import ctypes
import threading
import weakref

import torch
from torch._dynamo.utils import preserve_rng_state
from torch._inductor.cudagraph_utils import CUDAGraphPolicy

from . import undo_log

MAX_RECORDINGS = 16
_equal = torch._C._tensors_data_ptrs_at_indices_equal

# The check in front of a launch ahead is host time while the GPU has nothing to do. PyTorch's own function above
# costs 80 ns a tensor (31 us for a decode step's 396 static inputs: a list lookup, a cast and a reference count
# per tensor). The recording holds the storages, so the same question is asked of them directly by a compiled loop.
_NATIVE = r"""
// 1 if every word at slots[i] (where a StorageImpl keeps its data pointer) still holds expected[i]
extern "C" int lean_same(const void* const* const* slots, const void* const* expected, long n)
{
    int same = 1;
    for (long i = 0; i < n; i++) same &= (*slots[i] == expected[i]);
    return same;
}
"""
_native = []  # [(the compiled function, offset of the data pointer in a StorageImpl)], or [None] once it failed


def _word(address):
    return ctypes.c_void_p.from_address(address).value or 0


def _native_check():
    """(function, offset): the loop above, compiled by g++ at first use and kept in Inductor's cache directory, and
    where a StorageImpl keeps its data pointer (found on a storage made here: the word must follow a resize).
    None if either cannot be had; PyTorch's own function is used then."""
    if not _native:
        _native.append(None)
        try:
            import hashlib
            import os
            import subprocess
            import tempfile

            from torch._inductor.codecache import cache_dir

            t = torch.empty(16)
            storage = t.untyped_storage()
            impl, before = storage._cdata, storage.data_ptr()
            offsets = [8 * k for k in range(1, 16) if _word(impl + 8 * k) == before]
            t.resize_(1 << 16)
            storage = t.untyped_storage()
            after = storage.data_ptr()
            if not offsets or storage._cdata != impl or after == before or _word(impl + offsets[0]) != after:
                return None
            directory = os.path.join(cache_dir(), "lean_cudagraph")
            os.makedirs(directory, exist_ok=True)
            so = os.path.join(directory, "same_" + hashlib.sha256(_NATIVE.encode()).hexdigest()[:16] + ".so")
            if not os.path.exists(so):
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    source, built = os.path.join(tmp, "same.cpp"), os.path.join(tmp, "same.so")
                    with open(source, "w") as f:
                        f.write(_NATIVE)
                    subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-o", built, source], check=True, capture_output=True, timeout=120)
                    os.replace(built, so)
            fn = ctypes.CDLL(so).lean_same
            fn.restype, fn.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
            slots = (ctypes.c_void_p * 2)(impl + offsets[0], impl + offsets[0])
            good, bad = (ctypes.c_void_p * 2)(after, after), (ctypes.c_void_p * 2)(after, before)
            if fn(ctypes.addressof(slots), ctypes.addressof(good), 2) == 1 and fn(ctypes.addressof(slots), ctypes.addressof(bad), 2) == 0:
                _native[0] = (fn, offsets[0])
        except Exception:
            pass
    return _native[0]


def _native_anchors(anchors):
    """(function, slots, expected, n, the two arrays) to ask the compiled loop about ANCHORS' storages, or None.
    Every storage is looked at here once: its word must be its data pointer now."""
    native = _native_check()
    if native is None or not anchors:
        return None
    fn, offset = native
    slots, expected = [], []
    for t in anchors:
        storage = t.untyped_storage()
        slot, ptr = storage._cdata + offset, storage.data_ptr()
        if _word(slot) != ptr:
            return None
        slots.append(slot)
        expected.append(ptr)
    n = len(slots)
    slots, expected = (ctypes.c_void_p * n)(*slots), (ctypes.c_void_p * n)(*expected)
    return fn, ctypes.addressof(slots), ctypes.addressof(expected), n, slots, expected



class _State(threading.local):
    pending = None  # (LeanReplay, Recording): launched ahead on this thread, not yet taken
    watch = None    # a list while watch() is open on this thread
    undone = 0      # launches taken back on this thread


_state = _State()


def pending():
    return _state.pending


def undone():
    """How many launches were taken back on this thread so far."""
    return _state.undone


def take_back():
    """Undo this thread's pending launch, if there is one. True if one was undone."""
    p = _state.pending
    if p is None:
        return False
    _state.pending = None
    _state.undone += 1
    p[1].log.undo()
    return True


@contextlib.contextmanager
def watch():
    """Collects (replay, recording) for every LeanReplay call inside that was served by a replay of a recording, and
    (replay, None) for every other LeanReplay call (plain run, recording, CUDA graph trees)."""
    prior, _state.watch = _state.watch, []
    try:
        yield _state.watch
    finally:
        _state.watch = prior


class Recording:
    """One CUDA graph of a compiled function, for one set of addresses of its static inputs.

    undoable: every input the graph writes is restored by `log` (the kernels of reusable.small_batch stored what they
    overwrote), the graph draws no random numbers, and it has no input to copy in: a replay can be taken back bit
    for bit by log.undo(), except for the recording's own memory (its outputs and intermediates)."""

    __slots__ = ("graph", "ptrs", "anchors", "anchor_ptrs", "anchor_idxs", "native", "outputs", "copies", "log", "undoable", "handed")

    def memory_in_place(self):
        """The memory this was recorded over is still there: `anchors` are aliases of the static inputs made at the
        recording (they hold the storages, so the memory is not given back when a caller's tensor dies or is pointed
        elsewhere), and no storage was resized since (its data would be elsewhere). Whether the CALLER's tensors
        are still these is another question, answered by the call's own check of its inputs' addresses.
        The aliases are this recording's alone (nothing points them elsewhere), so it is enough that every storage
        still has its data where it was: one compiled loop over the storages (`native`), or PyTorch's function over
        the aliases when that loop cannot be had."""
        native = self.native
        if native is not None:
            return native[0](native[1], native[2], native[3]) == 1
        return _equal(self.anchors, self.anchor_ptrs, self.anchor_idxs)

    def outputs_alive(self):
        for ref in self.handed:
            if ref() is not None:
                return True
        return False

    def hand_out(self):
        outs = [o.detach() if isinstance(o, torch.Tensor) else o for o in self.outputs]
        self.handed = [weakref.ref(o) for o in outs if isinstance(o, torch.Tensor)]
        return outs


class LeanReplay:
    def __init__(self, model, static_input_idxs, mutated_input_idxs, device_index, stock):
        self.model = model
        self.static = sorted(set(static_input_idxs))
        self.mutated = sorted(set(mutated_input_idxs))
        self.device_index = device_index
        self.make_stock = stock
        self.stock = None           # Inductor's CUDA graph trees over the same model, when they are needed
        self.stock_only = not set(self.mutated) <= set(self.static)
        self.warm = False
        self.thread = None
        self.recordings = {}
        self.last = None

    # -- the ordinary call ---------------------------------------------------------------------------------------
    def __call__(self, inputs):
        state = _state
        if state.pending is not None:
            replay, rec = state.pending
            if replay is self and _equal(inputs, rec.ptrs, self.static):
                state.pending = None
                if state.watch is not None:
                    state.watch.append((self, rec))
                inputs.clear()
                return rec.hand_out()
            take_back()
        if self.thread is None:
            self.thread = threading.get_ident()
        if self.stock_only or threading.get_ident() != self.thread:
            self.stock_only = True
            return self._trees(inputs)
        rec = self.last
        if rec is None or not _equal(inputs, rec.ptrs, self.static):
            rec = self._lookup(inputs)
            if rec is None:
                if state.watch is not None:
                    state.watch.append((self, None))
                return self._first(inputs)
            self.last = rec
        if rec.outputs_alive():
            return self._trees(inputs)
        for i, own in rec.copies:
            own.copy_(inputs[i])
        inputs.clear()
        rec.graph.replay()
        if state.watch is not None:
            state.watch.append((self, rec))
        return rec.hand_out()

    def _trees(self, inputs):
        if _state.watch is not None:
            _state.watch.append((self, None))
        if self.stock is None:
            self.stock = self.make_stock(self.model)
        return self.stock(inputs)

    def _lookup(self, inputs):
        if len(self.recordings) < 2:
            return None  # (the only recording is self.last, which did not match)
        key = self._key(inputs)
        return None if key is None else self.recordings.get(key)

    def _key(self, inputs):
        try:
            return tuple(inputs[i].data_ptr() for i in self.static)
        except AttributeError:
            return None

    def _first(self, inputs):
        device = torch.device("cuda", self.device_index)
        if not all(isinstance(t, torch.Tensor) and t.device == device for t in inputs):
            self.stock_only = True
            return self._trees(inputs)
        if not self.warm:
            # a plain run: handles, workspaces and kernels that are made on first use are made outside a capture
            self.warm = True
            return self.model(inputs)
        if len(self.recordings) >= MAX_RECORDINGS:
            return self._trees(inputs)
        return self._record(inputs)

    def _record(self, inputs):
        from torch._inductor.cudagraph_trees import clear_cublas_manager, CUDAGraphCaptureControlFlowOpDispatchMode

        rec = Recording()
        static = set(self.static)
        rec.ptrs = [t.data_ptr() if i in static else None for i, t in enumerate(inputs)]
        rec.anchors = [inputs[i].detach() for i in self.static]
        rec.anchor_ptrs = [t.data_ptr() for t in rec.anchors]
        rec.anchor_idxs = list(range(len(rec.anchors)))
        rec.native = _native_anchors(rec.anchors)
        feed = list(inputs)
        rec.copies = []
        for i, t in enumerate(inputs):
            if i not in static:
                own = t.clone()
                rec.copies.append((i, own))
                feed[i] = own
        written = [inputs[i].data_ptr() for i in self.mutated]
        inputs.clear()
        rec.graph = torch.cuda.CUDAGraph()
        rec.log = undo_log.Log()
        rng = torch.cuda.get_rng_state(self.device_index)
        with (
            preserve_rng_state(),
            torch.cuda.device(self.device_index),
            clear_cublas_manager(),
            torch.cuda.graph(rec.graph, capture_error_mode="thread_local"),
            CUDAGraphCaptureControlFlowOpDispatchMode(),
            rec.log.recording(),
        ):
            outs = self.model(feed)
        del feed
        if not isinstance(outs, (list, tuple)):
            outs = (outs,)
        rec.outputs = list(outs)
        rec.handed = ()
        # (a capture runs nothing: the replay is this call's run)
        rec.graph.replay()
        rec.undoable = (not rec.copies and rec.log.covers(written)
                        and bool(torch.equal(rng, torch.cuda.get_rng_state(self.device_index))))
        self.recordings[tuple(rec.anchor_ptrs)] = rec
        self.last = rec
        return rec.hand_out()

    # -- a launch ahead of the call ------------------------------------------------------------------------------
    def launch(self, rec):
        """Replay REC now, before the call that will take it. False (nothing launched) unless the launch can be
        taken back exactly and the recording's memory is in place."""
        if (_state.pending is not None or self.stock_only or not rec.undoable or threading.get_ident() != self.thread
                or rec.outputs_alive() or not rec.memory_in_place()):
            return False
        rec.graph.replay()
        _state.pending = (self, rec)
        return True


class LeanReplayPolicy(CUDAGraphPolicy):
    def cudagraphify(self, model, example_inputs, static_input_idxs, *, device_index, is_backward, is_inference, **kwargs):
        from torch._inductor.compile_fx import cudagraphify

        def stock(model):
            return cudagraphify(model, static_input_idxs, device_index=device_index, is_backward=is_backward,
                                is_inference=is_inference, **kwargs)

        if is_backward or not is_inference or kwargs.get("kernel_free_cudagraph"):
            return stock(model)
        return LeanReplay(model, static_input_idxs, kwargs.get("mutated_input_idxs", ()), device_index, stock)
