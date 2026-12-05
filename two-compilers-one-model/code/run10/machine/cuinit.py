import ctypes, time, os, sys
cu = ctypes.CDLL("libcuda.so.1")
t = time.time(); r = cu.cuInit(0); print("timeout_env", os.environ.get("CUDA_FABRIC_INIT_TIMEOUT_MS"), "cuInit", r, f"{time.time()-t:.2f}s")
