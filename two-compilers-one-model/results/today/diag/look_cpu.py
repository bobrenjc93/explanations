"""look_cpu.py yolo|seq [CALLS...]: what torch.vm makes of a model on the CPU with its default passes, as
torch.vm.regions reports it: the candidate places by state after each of CALLS calls, the reasons of the places
that are not movable (with the source line of each call site), and the places that became regions.
yolo: TorchBench's yolov3 (eval, no_grad, float32, 2 images of 96x128) through a function that calls the model,
as the benchmark calls it. seq: a bare Conv2d + BatchNorm2d + LeakyReLU Sequential, with the state after every call."""
import collections, inspect, linecache, os, re, sys

BENCH = "/home/dev/local/g/benchmark"
os.chdir(BENCH)
sys.path.insert(0, BENCH)
import torch

which = sys.argv[1]
marks = sorted(int(a) for a in sys.argv[2:]) or [12, 60]
torch.manual_seed(0)
if which == "yolo":
    from torchbenchmark.models.yolov3 import Model
    model, _ = Model(test="eval", device="cpu", batch_size=None, extra_args=[]).get_module()
    x = torch.rand(2, 3, 96, 128)
else:
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), torch.nn.LeakyReLU(0.1))
    x = torch.rand(2, 3, 32, 32)
model.eval()


def call(*args, **kwargs):
    return model(*args, **kwargs)


fn = torch.vm(call)
SITE = re.compile(r"%\d+ (Call|Bytecode|LoadMethod\(\d+\))( \{[^}]*\})? ?")
files = {}


def source(r):
    """The source line of a place: its function is found by qualified name among the loaded modules."""
    name = r["function"]
    if not files:
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None) or ""
            if "/torch/" not in path and "yolov3" not in path:
                continue
            for obj in list(vars(module).values()):
                if inspect.isclass(obj):
                    for attr in list(vars(obj).values()):
                        f = getattr(attr, "__func__", attr)
                        if inspect.isfunction(f):
                            files.setdefault(f.__qualname__, f.__code__.co_filename)
                elif inspect.isfunction(obj):
                    files.setdefault(obj.__qualname__, obj.__code__.co_filename)
    path = files.get(name)
    numbers = [int(n) for n in re.findall(r"\d+", str(r["lines"]))]
    return linecache.getline(path, numbers[0]).strip()[:110] if path and numbers else "?"


def states():
    return collections.Counter(r["state"] for r in torch.vm.regions(fn))


last = None
with torch.no_grad():
    for i in range(1, max(marks) + 1):
        fn(x)
        if which == "seq":
            now = dict(states())
            if now != last:
                print(f"after call {i}: {len(torch.vm.regions(fn))} places: {sorted(now.items())}")
                last = now
        if i in marks:
            regions = torch.vm.regions(fn)
            print(f"== after {i} calls: {len(regions)} places: {sorted(collections.Counter(r['state'] for r in regions).items())}")
            why = collections.Counter(SITE.sub("", str(r["why"]))[:110] for r in regions if r["state"] == "not movable")
            for text, n in why.most_common(6):
                print(f"   not movable, {n:3d}: {text}")
            if i == max(marks):
                never = [r for r in regions if r["state"] == "not movable" and "never ran" in str(r["why"])]
                by_fn = collections.Counter(r["function"] for r in never)
                print(f"   'never ran': {len(never)} call sites; the functions with most of them:")
                for name, n in by_fn.most_common(5):
                    sample = [r for r in never if r["function"] == name][:3]
                    print(f"     {n:3d} in {name}; e.g. " + " | ".join(f"{r['where'].split(' line ')[-1]}: {source(r)}" for r in sample))
                other = [r for r in regions if r["state"] == "not movable" and "never ran" not in str(r["why"])]
                print(f"   not movable for another reason: {len(other)}")
                for r in other[:12]:
                    print(f"     {r['where']}: {source(r)}  <- {SITE.sub('', str(r['why']))[:140]}")
                for state in sorted({r["state"] for r in regions} - {"not movable"}):
                    rows = [r for r in regions if r["state"] == state]
                    print(f"   {state}: {len(rows)}")
                    for r in rows[:8]:
                        print(f"     {r['where']} ({r['kind']}, lines {r['lines']}): {source(r)}" + (f"  <- {str(r['why'])[:100]}" if r.get("why") else ""))
