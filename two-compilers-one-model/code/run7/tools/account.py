#!/usr/bin/env python3
"""account.py [ROOT] [--start EPOCH --end EPOCH]: who held a climb's GPU lock, and what an official measurement's
held_s is made of, from the logs alone (TASK/SIDE/log.jsonl rows and TASK/SIDE/gpu.log). Reads, writes nothing.
New in hill7 (hill6 had no such tool): it wrote docs/climb6_gpu_account.md from hill6's logs; ROOT defaults to hill6.

Sources and what they can say:
  log.jsonl row      time (the row is written right after the lock is given back), held_s (lock held, without the
                     snapshot), lock_wait_s, per process: shared_lock_wait_s, quiet_wait_s, first_call_s, warmup_s,
                     qps_runs, qps_unsynced_runs, eager_qps_runs, eager_qps_unsynced_runs.
  gpu.log line       the end of a `run --gpu` job, its wait for the experiment's lock and the seconds it held it
                     (which include its wait for the machine's lock).
What a row does NOT hold: the seconds of each process, so the start of a process (Python, torch, the model), the
references, the accuracy checks and the probes are one remainder here (hill7's bench.py records them: `phase_s`)."""
import calendar, json, os, re, sys, time

ROOT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "<the experiment>"
ARGS = dict(zip(sys.argv[1:], sys.argv[2:]))
START = float(ARGS.get("--start", 1796073650))  # 2026-11-30 21:20:50 UTC: the sixth climb
END = float(ARGS.get("--end", START + 10800))
TASKS = [t for t in json.load(open(os.path.join(ROOT, "tasks.json")))]
# The calls one process makes (TASK/bench.py of hill6): items per call, eager calls (warm + synchronized, back to
# back), timed calls, back-to-back calls (one block is not timed).
CALLS = {"yolov3": (8, 130, 100, 400, 440), "llm": (8, 130, 100, 400, 440), "generate": (272, 20, 16, 80, 88)}  # generate: about 17 new tokens x 16 sequences per call
LINE = re.compile(r"(\S+) (\S+) (\S+) waited (\d+) for the experiment's lock, then (\d+) s with the wait for the machine's, rc (\d+) load \S+ (\w): (.*)")


def rows_of(task, side):
    path = os.path.join(ROOT, task, side, "log.jsonl")
    return [json.loads(line) for line in open(path) if line.strip()] if os.path.exists(path) else []


def jobs_of(task, side):
    path = os.path.join(ROOT, task, side, "gpu.log")
    out = []
    for line in (open(path) if os.path.exists(path) else ()):
        m = LINE.match(line)
        if m:
            end = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ"))
            out.append({"end": end, "waited": int(m.group(4)), "held": int(m.group(5)), "rc": int(m.group(6)), "how": m.group(7), "command": m.group(8)})
    return out


def pieces(task, r):
    """Seconds of one official row's held_s by piece, from its fields."""
    items, eager_synced, eager_unsynced, timed, unsynced = CALLS[task]
    n = r["n"]
    p = {
        "wait for the machine's lock": sum(r["shared_lock_wait_s"]),
        "wait for a quiet container": sum(v + 3.0 for v in r["quiet_wait_s"]),  # the look itself is 3 s (measure.py wait_until_quiet)
        "compile (build + first call)": sum(v for v in r["first_call_s"] if v),
        "warm-up": sum(v for v in r["warmup_s"] if v),
        "timed runs, synchronized": sum(items * timed / q for q in r["qps_runs"] if q),
        "timed runs, back to back": sum(items * unsynced / q for q in r["qps_unsynced_runs"] if q),
        "eager reference (timed)": sum(items * eager_synced / q for q in r["eager_qps_runs"] if q) + sum(items * eager_unsynced / q for q in r["eager_qps_unsynced_runs"] if q),
    }
    p["rest: process start, model, references, accuracy, probes, looks"] = r["held_s"] - sum(p.values())
    return n, p


def main():
    held, lines, waits = {}, [], []
    officials = []
    for task in TASKS:
        for side in ("tc", "vm"):
            for r in rows_of(task, side):
                if r.get("kind") != "official":
                    continue
                a, b = r["time"] - r["held_s"], r["time"]
                lines.append((a, b, f"{task} {side}", "official", r))
            for j in jobs_of(task, side):
                lines.append((j["end"] - j["held"], j["end"], f"{task} {side}", "own run", j))
    lines.sort(key=lambda v: v[0])
    at, gaps = START, []
    for a, b, who, kind, r in lines:
        a2, b2 = max(a, START), min(b, END)
        if b2 <= a2:
            continue
        held[(who, kind)] = held.get((who, kind), 0.0) + b2 - a2
        if a2 - at > 5:
            gaps.append((at, a2))
        at = max(at, b2)
        if kind == "official":
            officials.append((who, r))
            waits.append((r["time"] - r["lock_wait_s"] - r["held_s"], a, b, who, "official", r["lock_wait_s"]))
        else:
            waits.append((a - r["waited"], a, b, who, "own run", r["waited"]))
    if END - at > 5:
        gaps.append((at, END))
    window = (END - START) / 60

    print(f"# who held the experiment's lock, {window:.0f} minutes\n")
    print("| side | officials | min | of them waiting for the machine's lock | own `run --gpu` jobs | min |")
    print("|---|---|---|---|---|---|")
    total_o = total_j = total_s = 0.0
    for task in TASKS:
        for side in ("tc", "vm"):
            who = f"{task} {side}"
            o = held.get((who, "official"), 0.0)
            j = held.get((who, "own run"), 0.0)
            no = sum(1 for w, _ in officials if w == who)
            nj = sum(1 for a, b, w, k, r in lines if w == who and k == "own run" and min(b, END) > max(a, START))
            shared = sum(sum(r["shared_lock_wait_s"]) for w, r in officials if w == who)
            total_o, total_j, total_s = total_o + o, total_j + j, total_s + shared
            print(f"| {who} | {no} | {o / 60:.1f} | {shared / 60:.1f} | {nj} | {j / 60:.1f} |")
    rest = window - (total_o + total_j) / 60
    print(f"| all | {len(officials)} | {total_o / 60:.1f} | {total_s / 60:.1f} | {sum(1 for k in held if k[1] == 'own run')} sides | {total_j / 60:.1f} |")
    print(f"\nofficials {total_o / 60:.1f} min ({100 * total_o / 60 / window:.0f}%), own runs {total_j / 60:.1f} min ({100 * total_j / 60 / window:.0f}%), unexplained {rest:.1f} min ({100 * rest / window:.0f}%)")
    print("unexplained stretches (min after the start): " + ", ".join(f"{(a - START) / 60:.1f} to {(b - START) / 60:.1f} ({(b - a) / 60:.1f})" for a, b in gaps))

    print("\n# order of service (handed in -> served, min after the start; a line marked < was served before a job handed in earlier)\n")
    waits.sort(key=lambda v: v[1])
    for i, (handed, a, b, who, kind, waited) in enumerate(waits):
        later = sum(1 for h2, a2, *_ in waits[i + 1:] if h2 < handed)
        print(f"  {(handed - START) / 60:6.1f} -> {(a - START) / 60:6.1f}  waited {waited / 60:5.1f} min  {who:12s} {kind:8s}" + (f"  < {later} earlier job(s) still waiting" if later else ""))

    print("\n# places per side: jobs of one side that waited or ran at the same time\n")
    for task in TASKS:
        for side in ("tc", "vm"):
            mine = [(handed, b) for handed, a, b, who, kind, waited in waits if who == f"{task} {side}"]
            events = sorted([(a, 1) for a, b in mine] + [(b, -1) for a, b in mine])
            at = most = 0
            several, last = 0.0, None
            for t, step in events:
                if at >= 2:
                    several += t - last
                at, last = at + step, t
                most = max(most, at)
            print(f"  {task} {side}: {len(mine)} jobs, at most {most} at once, {several / 60:.0f} min with two or more")

    print("\n# what one official's held_s is made of (seconds; in the window)\n")
    names = None
    sums, count, n_processes = {}, 0, 0
    per_row = []
    for who, r in officials:
        n, p = pieces(who.split()[0], r)
        names = names or list(p)
        per_row.append((who, r, n, p))
        count, n_processes = count + 1, n_processes + n
        for k, v in p.items():
            sums[k] = sums.get(k, 0.0) + v
    print("| row (qps) | n | held_s | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for who, r, n, p in per_row:
        print(f"| {who} {r['qps'] or 0:.0f} | {n} | {r['held_s']:.0f} | " + " | ".join(f"{p[k]:.0f}" for k in names) + " |")
    total = sum(sums.values())
    print(f"| mean of {count} rows | {n_processes / count:.1f} | {total / count:.0f} | " + " | ".join(f"{sums[k] / count:.0f}" for k in names) + " |")
    print(f"| share | | 100% | " + " | ".join(f"{100 * sums[k] / total:.0f}%" for k in names) + " |")
    print(f"| per process | 1 | {total / n_processes:.0f} | " + " | ".join(f"{sums[k] / n_processes:.1f}" for k in names) + " |")
    # What an official would hold the GPU alone for, from the same fields: (a) whole processes alone, without the
    # eager reference, the accuracy checks and the probes (their start and model load, which a row does not hold, come
    # on top); (b) hill7: processes prepared before, only settled (3 to 8 s each) and timed alone, one look (2 s).
    a = [p["compile (build + first call)"] + p["warm-up"] + p["timed runs, synchronized"] + p["timed runs, back to back"] for who, r, n, p in per_row]
    b = [(p["timed runs, synchronized"] + p["timed runs, back to back"] + 2 + 3 * n, p["timed runs, synchronized"] + p["timed runs, back to back"] + 2 + 8 * n) for who, r, n, p in per_row]
    print(f"\nalone on the GPU per official, from the same fields: (a) compile + warm-up + timing in the timed place: mean {sum(a) / len(a):.0f} s, {min(a):.0f} to {max(a):.0f}, "
          f"{sum(1 for v in a if v <= 90)} of {len(a)} rows within 90 s (process start and model load come on top);")
    print(f"  (b) prepared before, settled (3 to 8 s a process) and timed alone: {min(v[0] for v in b):.0f} to {max(v[1] for v in b):.0f} s, mean {sum(v[0] + v[1] for v in b) / 2 / len(b):.0f} s, "
          f"{sum(1 for v in b if v[1] <= 90)} of {len(b)} rows within 90 s")
    quiet = [(who, r, n, p) for who, r, n, p in per_row if sum(r["shared_lock_wait_s"]) < 1.0]
    if quiet:
        print(f"\nrows that did not wait for the machine's lock at all ({len(quiet)}): held_s per process "
              + ", ".join(f"{who} {r['held_s'] / n:.0f}" for who, r, n, p in quiet))
        print("their rest per process (process start, model, references, accuracy, probes, looks): "
              + ", ".join(f"{who} {p[names[-1]] / n:.0f}" for who, r, n, p in quiet))


if __name__ == "__main__":
    main()
