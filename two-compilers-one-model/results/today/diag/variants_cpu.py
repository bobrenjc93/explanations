"""Does any form of the call give torch.vm a region on yolov3 today? CPU, float32, 2 images of 96x128."""
import os, sys, collections
BENCH = "/home/dev/local/g/benchmark"
os.chdir(BENCH); sys.path.insert(0, BENCH)
import torch
from torchbenchmark.models.yolov3 import Model
which = sys.argv[1]
model, _ = Model(test="eval", device="cpu", batch_size=None, extra_args=[]).get_module()
model.eval()
x = torch.rand(2, 3, 96, 128)
if which == "wrapper60":
    def call(*args, **kwargs):
        return model(*args, **kwargs)
    fn, n = torch.vm(call), 60
elif which == "module":
    fn, n = torch.vm(model), 12
elif which == "forward":
    fn, n = torch.vm(model.forward), 12
elif which == "conv":
    conv = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), torch.nn.LeakyReLU(0.1)).eval()
    def call(a):
        return conv(a)
    fn, n = torch.vm(call), 12
with torch.no_grad():
    for i in range(n):
        fn(x)
    regions = torch.vm.regions(fn)
print(which, "regions:", len(regions), collections.Counter(r["state"] for r in regions).most_common())
