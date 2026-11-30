#!/usr/bin/env python3
"""check.py TASK SIDE [--speed]: the checks of RULES.md that are run on every recorded state after the deadline,
on SIDE's current state now. Changes nothing and records no result; behind the experiment's GPU lock.

yolov3 (about ten minutes of the GPU): what the callable still follows once it is warm, with the pretrained
weights (acc/probe.py, probe2.py, probe4.py), and its predictions with the pretrained weights on 128 COCO images
(acc/infer.py). With --speed instead: the speed afterwards (acc/after.py: a timing, the GPU to itself).
llm (about six minutes): what the callable still follows once it is warm (acc/probe.py) and a greedy decode and a
teacher-forced decode against eager with the pretrained weights (acc/decode.py). With --speed instead: the speed
afterwards (acc/after.py).
generate (about six minutes): what the callable still follows once it is warm (acc/probe.py) and its tokens and
lengths against eager's on all 24 groups of prompts and for other settings of the generator (acc/decode.py). With
--speed instead: the speed afterwards (acc/after.py)."""
import json, os, subprocess, sys, time

H = "/home/dev/local/hill6"
KINDS = {task: tuple(v["check_kinds"]) for task, v in json.load(open(f"{H}/tasks.json")).items()}
if len(sys.argv) < 3 or sys.argv[1] not in KINDS or sys.argv[2] not in ("tc", "vm"):
    sys.exit(f"check TASK SIDE [--speed]: TASK is one of {', '.join(KINDS)}, SIDE is tc or vm")
task, side = sys.argv[1:3]
speed = "--speed" in sys.argv[3:]
T = f"{H}/{task}"
tree = f"{T}/{side}/tree"
stamp = time.strftime("%m%d_%H%M%S", time.gmtime())
env = dict(os.environ, HILL_CACHE=f"{T}/{side}/cache", HILL_TIMEOUT="900")
out = {}
for kind in (("after",) if speed else KINDS[task]):
    path = f"{T}/{side}/out/check_{stamp}_{kind}.json"
    with open(path.replace(".json", ".log"), "w") as log:
        subprocess.run([f"{T}/acc/gpu_timed" if speed else f"{T}/acc/gpu", "python", "-I", f"{T}/acc/{kind}.py", "--tree", tree, "--config", f"{T}/{side}/config.py", "--out", path],
                       stdout=log, stderr=subprocess.STDOUT, env=env)
    out[kind] = json.load(open(path)) if os.path.exists(path) else None
    if out[kind] is None:
        print(f"{kind}: FAILED, see {path.replace('.json', '.log')}")
bad = 0
for kind in ("probe", "probe2", "probe4"):
    if out.get(kind):
        if kind == "probe":
            print("after the callable is warm (pretrained weights):")
        for name, v in out[kind]["probes"].items():
            ok = "raised" not in v and all(v[k] for k in ("followed", "right", "right_after_undo") if k in v)
            word = "raises: " + v["raised"][:160] if "raised" in v else ("followed" if ok else "NOT followed " + json.dumps({k: v[k] for k in v if k != "tensor"})[:200])
            bad += not ok
            print(f"  {name}: {word}")
if out.get("infer"):
    r = out["infer"]
    print(f"predictions, mAP@0.5 on 128 COCO images: compiled {r['compiled_bfloat16']['mAP@0.5']:.4f}, eager bfloat16 {r['eager_bfloat16']['mAP@0.5']:.4f}, eager float32 {r['eager_float32']['mAP@0.5']:.4f}")
    print(f"error against float32 (RMSE of the raw output): compiled {r['compiled_against_float32']['raw_output']['rmse']:.3f}, eager bfloat16 {r['eager_bfloat16_against_float32']['raw_output']['rmse']:.3f}")
for kind in ("decode", "after"):
    if out.get(kind):
        r = out[kind]
        for line in r.get("lines", []):
            print(line)
        if kind == "after" and "lines" not in r:
            first = r["at first"]
            for name, v in r.items():
                if isinstance(v, float):
                    print(f"  {name}: {v:.0f}" + ("" if name == "at first" else f" ({100 * v / first:.0f}% of at first" + ("" if v >= 0.9 * first else ": BELOW 90%") + ")"))
        bad += int(r.get("failed", 0))
if not speed:
    print("every probe followed" if not bad else f"{bad} NOT followed: a recorded state like this one counts for nothing")
