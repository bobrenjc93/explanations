#!/usr/bin/env python3
"""dry_bench.py --phase timed|checks|eager --config FILE --out JSON [--gate DIR] [--probes]: what measure.py runs
in place of TASK/bench.py in a dry run (HILL_DRY=1): the same phases and the same gate (tools/hill_gate.py), every
piece of work a sleep. No torch, no GPU.
New in hill7 (hill6's dry run, HILL_DRY_PROCESSES, ran the real bench.py on the GPU).

HILL_DRY_BENCH is a JSON object of seconds (divided by HILL_DRY_SCALE) and of what to play:
  start, compile, warmup, settle, timed, checks, eager     how long each piece takes
  qps, noise                                               the number a take reports, and its spread
  fail: "prepare" | "take" | "checks"                      the process ends there with status 1
  hang: "prepare" | "take" | "checks"                      the process never gets past there (the place's limit must)
  wrong: true                                              the checks say the results are not eager's"""
import argparse, json, os, random, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hill_gate import Gate

parser = argparse.ArgumentParser()
parser.add_argument("--phase", required=True, choices=("timed", "checks", "eager"))
parser.add_argument("--config")
parser.add_argument("--out", required=True)
parser.add_argument("--gate")
parser.add_argument("--probes", action="store_true")
args = parser.parse_args()
SCALE = float(os.environ.get("HILL_DRY_SCALE") or 1.0)
play = {"start": 12, "compile": 8, "warmup": 25, "settle": 4, "timed": 3, "checks": 80, "eager": 20, "qps": 5000.0, "noise": 0.01}
play.update(json.loads(os.environ.get("HILL_DRY_BENCH") or "{}"))


def work(name, at=None):
    if play.get("fail") == (at or name):
        sys.exit(1)
    time.sleep(1e9 if play.get("hang") == (at or name) else play[name] / SCALE)


def number():
    return play["qps"] * (1 + random.uniform(-play["noise"], play["noise"]))


result = {"torch": "dry", "config": args.config, "phase": args.phase, "dry_run": True}
if args.phase == "eager":
    work("eager")
    result.update(eager_qps=number() / 10, eager_qps_unsynced=number() / 10, throttled_while_timing_s=0.0)
elif args.phase == "checks":
    work("checks")
    result.update(accuracy_ok=not play.get("wrong"), unsynced_ok=not play.get("wrong"), unsynced_results_checked=440, unsynced_results_right=440, error_over_eager_error=1.0,
                  qps=number(), qps_unsynced=number())
    if args.probes:
        result.update(probes={"follows_weight_update": True}, probes_required=["follows_weight_update"])
else:
    gate = Gate(args.gate)
    work("start", "prepare")
    work("compile", "prepare")
    gate.say("compiled", {"first_call_s": play["compile"]})
    work("warmup", "prepare")
    result.update(first_call_s=play["compile"], warmup_s=play["warmup"], warmup_calls=300)
    gate.say("ready", dict(result))
    take = 0
    while True:
        go = gate.park(take)
        if go is None:
            break
        work("settle", "take")
        work("timed", "take")
        result.update(qps=number(), qps_unsynced=number() * 1.1, settle_s=play["settle"], timed_s=play["timed"], throttled_while_timing_s=0.0, take=take)
        gate.say(f"take_{take}", dict(result))
        take += 1
with open(args.out + ".tmp", "w") as f:
    json.dump(result, f)
os.replace(args.out + ".tmp", args.out)
