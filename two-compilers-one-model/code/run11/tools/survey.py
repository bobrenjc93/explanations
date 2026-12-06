"""survey.py TASK SIDE [--config FILE] [--calls N] [--json OUT]: what of a call your compiler has, and why not the
rest, for your current config.py. Nothing is timed and nothing is recorded. Run it as

    /home/dev/local/hill11/run TASK SIDE --gpu --untimed --limit 300 python /home/dev/local/hill11/tools/survey.py TASK SIDE

(an untimed job of the queue: it times nothing. Changed from hill6 only in this command and the path.)

The model, its inputs and the way the callable is called are bench.py's of the task. After CALLS calls (default 80):

side vm   every place of `torch.vm.regions(fn)`: the regions (operators, runs per call over 20 more calls, variants,
          misses) and, for every place that is no region, its state and the engine's reason in its own words,
          grouped and counted; region runs per call, operators in regions per call, and all operators of one call
          (the engine's operator log of the program's own function).
          The calls that end a region, each with its reason, come from a cfg pass that only reads; put it into
          your own pass list, behind the other cfg passes and before the first block pass:
              def look(cfg):
                  for c in cfg.opaque_calls():
                      print(cfg.qualname, c.line, getattr(c.callee, "__qualname__", type(c.callee).__name__), "|", cfg.why_opaque(c))
          hill10: where build() returns a plain function around the function `torch.vm` made (the ninth climb's
          final configuration does: its step also asks for huge pages behind two calls), the survey cannot ask
          `torch.vm.regions` of the wrapper: it reads the function the wrapper carries as its attribute `compiled`
          (`step.compiled = compiled`) and says so in its first line. The calls are still made through the wrapper.
side tc   the frames torch.compile compiled (how often each, and why it compiled one again), its graph breaks with
          their reasons, the number of graphs; and what it compiled during 20 more calls (0 when it is settled).

This file is the same for both sides and is not to be changed by either."""
import argparse, collections, copy, importlib.util, json, os, random, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = json.load(open(f"{H}/tasks.json"))
p = argparse.ArgumentParser()
p.add_argument("task", choices=tuple(TASKS))
p.add_argument("side", choices=("tc", "vm"))
p.add_argument("--config")
p.add_argument("--calls", type=int, default=80)
p.add_argument("--json")
a = p.parse_args()
config_path = os.path.abspath(a.config or f"{H}/{a.task}/{a.side}/config.py")

import torch


def load_config(path):
    spec = importlib.util.spec_from_file_location("hill_config", path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


before_call = lambda: None
if a.task == "yolov3":
    BENCH = "/home/dev/local/g/benchmark"
    os.chdir(BENCH)
    sys.path.insert(0, BENCH)
    import numpy as np

    torch.manual_seed(1337)
    random.seed(1337)
    np.random.seed(1337)
    from torchbenchmark.models.yolov3 import Model

    model, _ = Model(test="eval", device="cuda", batch_size=None, extra_args=[]).get_module()
    model = model.eval().to(torch.bfloat16)
    generator = torch.Generator().manual_seed(1337)
    pool = [(torch.rand(8, 3, 384, 512, generator=generator).to("cuda").to(torch.bfloat16),) for _ in range(4)]
    build = lambda config: config.build(model, pool[0])
elif a.task == "llm":
    sys.path.insert(0, f"{H}/llm/acc")
    sys.dont_write_bytecode = True
    import common as C

    C.torch = torch
    model, groups, ids = C.load()
    pool = [(x,) for x in ids]
    lane = C.Lane(model)
    with torch.no_grad():
        lane.prefill(groups[0][:, :C.PREFIX])
    before_call = lane.prepare
    build = lambda config: config.build(model, pool[0], lane.cache)
elif a.task == "train":
    sys.path.insert(0, f"{H}/train")
    sys.dont_write_bytecode = True
    import task_common as C

    C.use_torch()
    groups = C.data()
    pool = [(C.batch_of(g),) for g in groups[:C.POOL]]
    model, optimizer, step = C.program()
    build = lambda config: config.build(model, pool[0], step)
elif a.task == "seq2seq":  # hill11 (the eleventh climb): a call has TWO arguments, (input_ids, attention_mask): task_common.prompts_of gives the pair
    sys.path.insert(0, f"{H}/seq2seq")
    sys.dont_write_bytecode = True
    import task_common as C

    C.use_torch()
    model, groups, stop, pad = C.load()
    pool = [C.prompts_of(g) for g in groups[:C.POOL]]
    generator = C.generator_for(model, stop, pad)
    build = lambda config: config.build(model, pool[0], generator)
else:
    sys.path.insert(0, f"{H}/generate")
    sys.dont_write_bytecode = True
    import task_common as C

    C.use_torch()
    model, groups, stop, pad = C.load()
    pool = [(C.prompts_of(g),) for g in groups[:C.POOL]]
    generator = C.generator_for(model, stop, pad)
    build = lambda config: config.build(model, pool[0], generator)

report = {"task": a.task, "side": a.side, "config": config_path, "calls": a.calls, "torch": os.path.dirname(torch.__file__)}
with (torch.enable_grad() if a.task == "train" else torch.no_grad()):  # a training step needs its gradients
    fn = build(load_config(config_path))
    for i in range(a.calls):
        before_call()
        fn(*pool[i % len(pool)])
    torch.cuda.synchronize()
    COUNT = 20
    if a.side == "vm":
        vm = torch.vm
        called = fn  # what the benchmark calls
        if not hasattr(fn, "__vm_program__") and hasattr(getattr(fn, "compiled", None), "__vm_program__"):
            fn = fn.compiled  # what torch.vm made: the regions are its
            print("== build() returned a plain function around the function torch.vm made (its attribute `compiled`): the regions below are that function's; every call was made through the wrapper")
        rows0 = {r["where"]: r.get("runs", 0) for r in vm.regions(fn)}
        for i in range(COUNT):
            before_call()
            called(*pool[i % len(pool)])
        torch.cuda.synchronize()
        rows = vm.regions(fn)
        runs = ops = 0.0
        print(f"== regions of {config_path} after {a.calls + COUNT} calls")
        for r in rows:
            if r["state"] == "region":
                per = (r["runs"] - rows0.get(r["where"], 0)) / COUNT
                runs += per
                ops += per * r["ops"]
                print(f"  region  {r['where']}: {r['ops']} operators, {per:g} runs per call, {r.get('variants')} variants, misses {r.get('misses') or 0}")
        reasons = collections.Counter((r["state"], str(r.get("why"))[:260]) for r in rows if r["state"] != "region")
        print("== places that are no region (state | the engine's reason | how many places)")
        for (state, why), n in reasons.most_common():
            print(f"  {state} | {why} | {n}")
        where = collections.defaultdict(list)
        for r in rows:
            if r["state"] not in ("region", "too small"):
                where[str(r.get("why"))[:260]].append(r["where"])
        print("== where the refused and not movable places are")
        for why, places in where.items():
            print(f"  {why}\n      " + "; ".join(places[:6]) + (f"; and {len(places) - 6} more" if len(places) > 6 else ""))
        report.update(region_runs_per_call=runs, ops_in_regions_per_call=ops, rows=[{k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in r.items()} for r in rows])
        try:
            before_call()
            _, log = torch._rust._oplog(fn.__vm_program__.fn, *pool[0])
            report["all_ops_of_one_call"] = len(log["ops"])
            report["all_ops_by_name"] = dict(collections.Counter(op["name"] for op in log["ops"]).most_common(30))
        except Exception as e:
            report["all_ops_of_one_call"] = f"not counted ({type(e).__name__}: {e})"[:200]
        print(f"== {runs:g} region runs per call; {ops:g} operators in regions per call; all operators of one call: {report['all_ops_of_one_call']}")
        if isinstance(report.get("all_ops_by_name"), dict):
            print("   by name: " + ", ".join(f"{n} {k}" for k, n in list(report["all_ops_by_name"].items())[:16]))
    else:
        import torch._dynamo.utils as U

        metrics = U.get_compilation_metrics()
        frames = collections.OrderedDict()
        for m in metrics:
            key = f"{m.co_name} ({os.path.basename(m.co_filename or '')}:{m.co_firstlineno})"
            frames.setdefault(key, {"compiles": 0, "reasons": []})
            frames[key]["compiles"] += 1
            if m.recompile_reason:
                frames[key]["reasons"].append(str(m.recompile_reason)[:300])
        n = len(metrics)
        for i in range(COUNT):
            before_call()
            fn(*pool[i % len(pool)])
        torch.cuda.synchronize()
        later = len(U.get_compilation_metrics()) - n
        print(f"== frames torch.compile compiled for {config_path} in {a.calls} calls: {n} ({len(frames)} distinct), recompiles {sum(bool(m.recompile_reason) for m in metrics)}, "
              f"graphs {U.counters['stats'].get('unique_graphs')}; compiled during {COUNT} more calls: {later}")
        for key, f in frames.items():
            print(f"  {key}: compiled {f['compiles']} time(s)" + "".join(f"\n      again because: {r}" for r in f["reasons"][:4]))
        print("== graph breaks (how often | reason)")
        for reason, count in U.counters["graph_break"].most_common(20):
            print(f"  {count} | " + " ".join(str(reason).split())[:300])
        failed = [f"{m.co_name}: {m.fail_type}: {str(m.fail_reason)[:200]}" for m in metrics if m.fail_type]
        for line in failed[:8]:
            print(f"  FAILED TO COMPILE {line}")
        report.update(frames_compiled=n, distinct_frames=len(frames), frames=frames, compiled_later=later, graph_breaks={" ".join(str(k).split())[:300]: v for k, v in U.counters["graph_break"].most_common(20)})
if a.json:
    with open(a.json, "w") as f:
        json.dump(report, f, indent=1, default=str)
