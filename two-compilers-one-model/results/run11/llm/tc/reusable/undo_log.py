"""What a launch has to leave behind so that it can be taken back exactly.

A compiled step that writes a static key-value cache changes memory the caller can see: one row of every layer's
keys and values, and every layer's position. A caller that wants to launch such a step BEFORE it knows the launch
is wanted (reusable.launch_ahead) needs a way back that restores that memory bit for bit. This module is the way
back, for the kernels of reusable.small_batch:

- While a `Log` is recording (`with log.recording():`, around the capture of a CUDA graph), the kernels that write
  are told to store what they overwrite, and say what they changed:
    note_rows(keys, values)   the attention step writes one row of KEYS and VALUES: it returns a buffer for the two
                              old rows and one for the position it wrote at, which the kernel fills on every launch.
    note_advance(pos, c)      a launch adds C to the 0-dim int64 tensor POS.
    note_unknown_write()      a write this log cannot take back (a path without the storing kernel).
- `log.covers(pointers)` says whether every written tensor (by the address of its data) is one this log can restore.
- `log.undo()` launches the restoring kernels on the current stream: the saved rows go back where they were, and
  the advances are subtracted. No operator of PyTorch touches the caller's tensors (their version counters stay).

A log holds aliases of the tensors it restores, made when they were noted (and the buffers): it restores the memory
the launch wrote, and keeps that memory alive."""
import contextlib
import threading

import torch

_SRC = r"""
typedef unsigned short u16;
// one block per (sequence, head): the row at *saved_pos gets its old elements back
extern "C" __global__ void undo_rows(u16* keys, u16* vals, const u16* __restrict__ saved, const long long* __restrict__ saved_pos,
                                     int B, int HK, int L, int D)
{
    const long long p = *saved_pos;
    if (p < 0 || p >= L) return;
    const int at = blockIdx.x;   // sequence * HK + head
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        keys[((size_t)at * L + p) * D + d] = saved[(size_t)at * D + d];
        vals[((size_t)at * L + p) * D + d] = saved[((size_t)B * HK + at) * D + d];
    }
}
extern "C" __global__ void undo_advance(long long* pos, int amount) { *pos -= (long long)amount; }
"""
_kernels = {}
_local = threading.local()


def _kernel(name):
    key = (name, torch.cuda.current_device())
    if key not in _kernels:
        _kernels[key] = torch.cuda._compile_kernel(_SRC, name)
    return _kernels[key]


def current():
    """The log that is recording on this thread, or None."""
    return getattr(_local, "log", None)


class Log:
    def __init__(self):
        self.rows = []       # (keys, values, saved, saved_pos)
        self.advances = []   # (pos, amount)
        self.unknown = False
        self._covered = set()

    @contextlib.contextmanager
    def recording(self):
        prior = current()
        _local.log = self
        try:
            yield self
        finally:
            _local.log = prior

    def covers(self, pointers):
        """Whether every tensor that starts at one of POINTERS is restored by undo()."""
        return not self.unknown and all(p in self._covered for p in pointers)

    def empty(self):
        return not self.rows and not self.advances

    def undo(self):
        for keys, values, saved, saved_pos in self.rows:
            B, HK, L, D = keys.shape
            _kernel("undo_rows")(grid=(B * HK, 1, 1), block=(min(D, 256), 1, 1), args=[keys, values, saved, saved_pos, B, HK, L, D])
        for pos, amount in self.advances:
            _kernel("undo_advance")(grid=(1, 1, 1), block=(1, 1, 1), args=[pos, amount])


def note_rows(keys, values):
    """Called by a kernel's wrapper that is about to write one row of KEYS and VALUES ([B, heads, L, D], bfloat16):
    (saved, saved_pos) for the kernel to fill, or (None, None) when nothing is recording."""
    log = current()
    if log is None:
        return None, None
    B, HK, L, D = keys.shape
    # (not filled here: under a capture a fill would be a kernel of the graph; the kernel that writes the rows
    # writes both buffers on every launch, and nothing is undone before a launch)
    saved = torch.empty(2, B, HK, D, dtype=keys.dtype, device=keys.device)
    saved_pos = torch.empty((), dtype=torch.int64, device=keys.device)
    _kernel("undo_rows")  # compiled now, not when the way back is needed
    _kernel("undo_advance")
    # (aliases: the launch writes the memory these have NOW; that is what is restored, whatever the caller's
    # tensor objects point to by the time of the undo)
    log.rows.append((keys.detach(), values.detach(), saved, saved_pos))
    log._covered.update((keys.data_ptr(), values.data_ptr()))
    return saved, saved_pos


def note_advance(pos, amount):
    log = current()
    if log is not None:
        if pos.is_cuda and pos.dtype == torch.int64 and pos.dim() == 0:
            log.advances.append((pos.detach(), int(amount)))
            log._covered.add(pos.data_ptr())
        else:
            log.unknown = True


def note_unknown_write():
    log = current()
    if log is not None:
        log.unknown = True
