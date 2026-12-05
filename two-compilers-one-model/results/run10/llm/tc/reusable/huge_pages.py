"""The process's heap in transparent huge pages.

Before a compiled graph is launched, Dynamo's guards and the check of the static inputs' addresses read a few
thousand small objects scattered over the heap (modules, dicts, tensors). With 4 KB pages much of that time is
misses of the address translation cache. `collapse()` asks the kernel to back the heap and the process's private
anonymous memory with 2 MB pages (madvise MADV_HUGEPAGE, then MADV_COLLAPSE where the kernel has it); `Once(after=N)`
does it once, behind the N-th call of whatever calls `after_call()`. Nothing computed depends on it; where the
kernel refuses, nothing happens."""
import ctypes, ctypes.util

MADV_HUGEPAGE, MADV_COLLAPSE = 14, 25
HUGE = 2 << 20


def _regions(least):
    """The writable private anonymous mappings of this process of at least LEAST bytes (the heap among them)."""
    out = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5 or not parts[1].startswith("rw") or parts[1][3] != "p":
                    continue
                name = parts[5] if len(parts) > 5 else ""
                if name not in ("", "[heap]") or parts[3] != "00:00":
                    continue
                a, b = (int(x, 16) for x in parts[0].split("-"))
                if b - a >= least:
                    out.append((a, b))
    except OSError:
        pass
    return out


def collapse(least=4 * HUGE):
    """madvise the heap and the large private anonymous mappings into huge pages. Returns the bytes advised."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
    except (OSError, AttributeError):
        return 0
    done = 0
    for a, b in _regions(least):
        a2, b2 = (a + HUGE - 1) & ~(HUGE - 1), b & ~(HUGE - 1)
        if b2 <= a2:
            continue
        if madvise(a2, b2 - a2, MADV_HUGEPAGE) != 0:
            continue
        madvise(a2, b2 - a2, MADV_COLLAPSE)  # best effort: an older kernel says EINVAL, and the pages come later
        done += b2 - a2
    return done


class Once:
    """collapse() once, behind the AFTER-th call of after_call()."""

    def __init__(self, after=16):
        self.left, self.advised = after, None

    def after_call(self):
        if self.left > 0:
            self.left -= 1
            if self.left == 0:
                try:
                    self.advised = collapse()
                except Exception:
                    self.advised = 0
