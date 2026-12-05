"""hold.py OUT SECONDS [STOPFILE]: the cheapest other process on the device: a bare CUDA context made with the
driver's library alone (no torch), held SECONDS or until STOPFILE exists, then destroyed. Writes its moments to OUT."""
import ctypes, os, sys, time

out, seconds = sys.argv[1], float(sys.argv[2])
stop = sys.argv[3] if len(sys.argv) > 3 else None
cu = ctypes.CDLL("libcuda.so.1")
ctx, dev = ctypes.c_void_p(), ctypes.c_int()
t0 = time.time()
rc = [cu.cuInit(0), cu.cuDeviceGet(ctypes.byref(dev), 0), cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)]
t1 = time.time()
with open(out, "a") as f:
    f.write(f"bare pid {os.getpid()} wanted {t0:.3f} made {t1:.3f} rc {rc}\n")
while time.time() - t1 < seconds and not (stop and os.path.exists(stop)):
    time.sleep(0.05)
rc = cu.cuCtxDestroy_v2(ctx)
with open(out, "a") as f:
    f.write(f"bare pid {os.getpid()} destroyed {time.time():.3f} rc {rc}\n")
