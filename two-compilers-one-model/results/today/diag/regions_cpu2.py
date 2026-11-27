"""Why does torch.vm lower so little of yolov3 today? The model on the CPU (float32, 2 images of 96x128), through
torch.vm with its default passes: the regions it forms and where and why each ends."""
import os, sys, collections, time
BENCH = "/home/dev/local/g/benchmark"
os.chdir(BENCH); sys.path.insert(0, BENCH)
import torch
from torchbenchmark.models.yolov3 import Model
benchmark = Model(test="eval", device="cpu", batch_size=None, extra_args=[])
model, _ = benchmark.get_module()
model.eval()
x = torch.rand(2, 3, 96, 128)

def call(*args, **kwargs):
    return model(*args, **kwargs)

fn = torch.vm(call)
with torch.no_grad():
    for i in range(12):
        t = time.perf_counter(); fn(x); print(f"call {i}: {time.perf_counter() - t:.3f} s", flush=True)
    regions = torch.vm.regions(fn)
import re
print("regions:", len(regions))
print("by state:", collections.Counter(r["state"] for r in regions).most_common())
print("by kind:", collections.Counter(r["kind"] for r in regions).most_common())
print("why:", collections.Counter(re.sub(r"%\d+ (Call|Bytecode) \{[^}]*\} ", "", str(r["why"]))[:100] for r in regions).most_common(12))
for r in [r for r in regions if r["state"] != "not movable"][:20]:
    print({k: (str(v)[:200]) for k, v in r.items()})
