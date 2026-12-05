#!/bin/bash
# preflight10.sh TASK: everything the START of the tenth climb needs, one line each: `OK what` or `MISSING what:
# why (and the command that makes it)`. It CHANGES NOTHING and starts nothing (no job of the queue, no process on
# the GPU). start.sh runs it and refuses unless it is clean. Exit status: 0 clean, 1 something is missing, 2 usage.
# New in hill10 (the tenth climb: docs/START10.md); the lost start.sh of the earlier climbs looked only for the
# start rows.
#   the texts       RULES.md and TASK/TASK.md are the tenth climb's; the two briefs are what tools/mkprompts.py
#                   writes now; every file a brief or a side's README names is there
#   each side       SKILL.md (vm: with reference/ and examples/, and it is the copy of the package in the side's
#                   tree AS THE TREE IS NOW: skill_source.txt's checksums; tc: SKILL.md and PROF.md are the copies
#                   of their sources as those are now), PROF.md, README.md (vm: the engine's
#                   text is in its marked place), prior/ (tc: with restoration/), as_written.txt (made from the
#                   state and the compiler as they are now), journal.md starts empty
#   the start state config.py is start_config.py; start_state.txt; tools/checkstart.sh --show says PASSED (for the
#                   state and the compiler as they are now)
#   the start rows  TASK/eager.json; ONE official row per side, counted, taken on this machine; the rows between
#                   TASK.md's markers are those rows (no placeholder left)
#   the snapshots   each side's tree has its repository, its ONE commit is the start row's snapshot, and the tree
#                   and config.py are what that commit holds (a change after the start row is NOT in it)
#   the checks      TASK/acc with every script tasks.json names, run_all.sh, verdict.py; the 91 announced programs;
#                   the private directory OPEN with its 124 programs, run_programs.py and run_states.py (start.sh
#                   closes it); tools/after.sh and what it runs
#   the machine     the queue's server runs and the queue is empty; the machine's GPU lock is free (machine/holders.sh:
#                   no test lane of the machine's other work holds it shared, nothing waits for it); nothing busy on
#                   the timing cores, their hyperthreads or the two sides' cores; no process on the GPU; no throttling
#                   in two seconds;
#                   start_time and the deadlines are NOT yet written; no after.sh of this task runs
# HILL_DRY=1: a trial: the task's directory and the briefs are under HILL_DRY_ROOT (a directory under work_dry/,
# default work_dry/default), the queue is the dry one, and the machine's own lines (cores, GPU, throttling) are
# not looked at. HILL_PRIVATE: the private directory (default /home/dev/local/hill10_private).
# HILL_PREFLIGHT_BUSY=PERCENT: what counts as busy on a core (default 40, as tools/watch_pair.py).
H=/home/dev/local/hill10
TASK=$1
grep -q "\"$TASK\"" $H/tasks.json 2> /dev/null && [ -n "$TASK" ] || { echo "preflight10.sh TASK (a task of tasks.json)" >&2; exit 2; }
if [ -n "$HILL_DRY" ]; then R=${HILL_DRY_ROOT:-$H/work_dry/default}; else R=$H; fi
case "$R" in "$H"|"$H"/work_dry/?*) ;; *) echo "preflight10: HILL_DRY_ROOT names a directory under $H/work_dry/" >&2; exit 2;; esac
exec python3 -I -B - "$H" "$R" "$TASK" "${HILL_PRIVATE:-/home/dev/local/hill10_private}" "${HILL_PREFLIGHT_BUSY:-40}" <<'PY'
import glob, hashlib, json, os, re, stat, subprocess, sys, time

H, R, task, P, BUSY = sys.argv[1:6]
BUSY = float(BUSY)
DRY = R != H
T = f"{R}/{task}"
missing = 0


def ok(what):
    print(f"OK       {what}")


def bad(what, why):
    global missing
    missing += 1
    print(f"MISSING  {what}: {why}")


def line(cond, what, why):
    ok(what) if cond else bad(what, why)
    return bool(cond)


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def sh(*command, **kw):
    try:
        r = subprocess.run(command, capture_output=True, text=True, timeout=kw.pop("timeout", 120), **kw)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 99, "", str(e)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


tasks = json.load(open(f"{H}/tasks.json"))
cores = json.load(open(os.environ.get("HILL_CORES_JSON") or f"{H}/cores.json"))
print(f"preflight10: task {task} in {R}" + (" (HILL_DRY: a trial; the machine's own lines are not looked at)" if DRY else "") + f"; {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC")

# ---- not started
line(not os.path.exists(f"{T}/start_time"), f"{task}/start_time is not written yet", "the task HAS STARTED (start.sh wrote it): there is no second start")
for side in ("tc", "vm"):
    line(not os.path.exists(f"{T}/{side}/deadline"), f"{task}/{side}/deadline is not written yet", "it is there: a deadline is written by start.sh alone, at the start")
line(not os.path.exists(f"{T}/work/after.lock") or sh("flock", "-n", f"{T}/work/after.lock", "true")[0] == 0, f"no tools/after.sh of {task} runs",
     f"{T}/work/after.lock is held: an after.sh of this task is running (look at {R}/work_after/after_{task}.out)")
line(not os.path.exists(f"{T}/agents.json"), f"{task}/agents.json is not there yet (it is written when the two arms are launched)",
     "it is there from an earlier launch: tools/tokens.py and tools/audit.py would read the wrong transcripts; move it aside")
line(not os.path.exists(f"{R}/work_watch/seen.txt") or not read(f"{R}/work_watch/seen.txt").strip(), "work_watch/ remembers nothing of an earlier watch",
     f"{R}/work_watch/seen.txt holds an earlier watch's reports (tools/watch_loop.sh would keep them back): move work_watch/ aside")

# ---- the texts
rules = read(f"{R}/RULES.md") or read(f"{H}/RULES.md") or ""
line("This is the tenth climb, and it is NOT a restart" in rules and "<the probes nobody was told of>" not in rules, "RULES.md is the tenth climb's",
     "it does not say \"This is the tenth climb, and it is NOT a restart\", or a placeholder is left in it")
text = read(f"{T}/TASK.md") or ""
line("## Where the tenth climb starts" in text, f"{task}/TASK.md is the tenth climb's", "it has no section \"Where the tenth climb starts\"")
if not DRY:
    rc, out, err = sh("python3", "-I", f"{H}/tools/mkprompts.py", "--check", task)
    line(rc == 0 and out.strip().endswith("none"), f"the two briefs of {task} are what tools/mkprompts.py writes now",
         (out.strip() or err.strip().split("\n")[-1]) + f" (python3 -I {H}/tools/mkprompts.py {task})")
named = {}
for side in ("tc", "vm"):
    brief = read(f"{R}/prompt_{side}_{task}.txt")
    if not line(brief is not None, f"prompt_{side}_{task}.txt", f"{R}/prompt_{side}_{task}.txt is not there (python3 -I {H}/tools/mkprompts.py {task})"):
        continue
    line("This climb, the tenth, is NOT a restart" in brief, f"prompt_{side}_{task}.txt is the tenth climb's", "it does not say \"This climb, the tenth, is NOT a restart\"")
    readme = read(f"{T}/{side}/README.md") or ""
    for source, body in ((f"prompt_{side}_{task}.txt", brief), (f"{task}/{side}/README.md", readme), (f"{task}/{side}/PROF.md", read(f"{T}/{side}/PROF.md") or "")):
        for path in re.findall(r"`(" + re.escape(R) + r"/[^`\s]*)", body):
            path = path.rstrip(".,:;)")
            if "TASK" in path.split("/") or "SIDE" in path.split("/") or path.endswith("/..."):
                continue
            named.setdefault(path, source)
late = {f"{T}/{side}/deadline" for side in ("tc", "vm")} | {f"{T}/{side}/journal.md" for side in ("tc", "vm")}
late |= {p for p in named if "/work/prof" in p or "YOUR_PROGRAM" in p}  # a report a side writes, a program of its own
gone = sorted(p for p in named if p not in late and not os.path.exists(p))
line(not gone, f"every file the two briefs, the two READMEs and the two PROF.md name is there ({len(named) - len(late & set(named))} paths)",
     "; ".join(f"{p} (named in {named[p]})" for p in gone[:8]) + (f"; and {len(gone) - 8} more" if len(gone) > 8 else ""))

# ---- each side
for side in ("tc", "vm"):
    D = f"{T}/{side}"
    name = f"{task}/{side}"
    line(os.path.isdir(f"{D}/tree/torch") and os.path.isdir(f"{D}/tree/reusable"), f"{name}/tree (torch/, reusable/)", "the side's tree is not set up")
    skill = read(f"{D}/SKILL.md")
    if line(bool(skill and skill.strip()), f"{name}/SKILL.md", "not there" + (f" (its source is work_setup/skill_tc/SKILL.md, written again by the side's restoration: bash {H}/work_setup/start10/put_tc_texts.sh installs it, PROF.md and both briefs)" if side == "tc" else f" (HILL_SKILL_ONLY=vm HILL_SKILL_VM={D}/tree/torch/vm bash {H}/tools/putskill.sh --allow ... {task})")) and side == "vm":
        src = f"{D}/tree/torch/vm"
        stale = []
        for row in (read(f"{D}/skill_source.txt") or "").split("\n")[1:]:
            parts = row.split()
            if len(parts) == 2 and (parts[1] == "SKILL.md" or parts[1].startswith("reference/")):
                if not os.path.exists(f"{src}/{parts[1]}") or sha(f"{src}/{parts[1]}") != parts[0]:
                    stale.append(parts[1])
        now = sorted(["SKILL.md"] + [f"reference/{os.path.basename(p)}" for p in glob.glob(f"{src}/reference/*.md")])
        copied = sorted(r.split()[1] for r in (read(f"{D}/skill_source.txt") or "").split("\n")[1:] if len(r.split()) == 2 and not r.split()[1].startswith("examples/"))
        line(not stale and now == copied and os.path.isdir(f"{D}/reference") and os.path.isdir(f"{D}/examples"), f"{name}/SKILL.md, reference/ and examples/ are the copy of the package in the tree as it is now",
             (f"the tree's text changed since the copy ({', '.join(stale or sorted(set(now) ^ set(copied)))})" if os.path.exists(f"{D}/skill_source.txt") else "skill_source.txt is not there")
             + f": HILL_SKILL_ONLY=vm HILL_SKILL_VM={src} bash {H}/tools/putskill.sh --allow NAMES {task} (docs/START10.md has the names)")
    line(bool((read(f"{D}/PROF.md") or "").strip()), f"{name}/PROF.md", "not there" + (f" (its source is work_setup/skill_tc/PROF.md: bash {H}/work_setup/start10/put_tc_texts.sh; a brief names the profile only where PROF.md is)" if side == "tc" else ""))
    if side == "tc":  # its two texts are copies of sources that were still being written on 5 December: a copy must be the source as it is now
        for text_name, record in (("SKILL.md", "skill_source.txt"), ("PROF.md", "prof_source.txt")):
            said = (read(f"{D}/{record}") or "").split("\n")
            m = re.search(r" from (\S+) \(", said[0]) if said and said[0] else None
            want = next((r.split()[0] for r in said[1:] if r.split()[1:] == [text_name]), None)
            if m and want and os.path.exists(f"{m.group(1)}/{text_name}"):
                line(sha(f"{m.group(1)}/{text_name}") == want and sha(f"{D}/{text_name}") == want, f"{name}/{text_name} is the copy of its source as it is now ({os.path.relpath(m.group(1), H)}/{text_name})",
                     f"{m.group(1)}/{text_name} changed since it was copied, or the copy was edited (bash {H}/work_setup/start10/put_tc_texts.sh)")
    readme = read(f"{D}/README.md") or ""
    line("WHERE YOU START" in readme, f"{name}/README.md is the tenth climb's", "it still says that the side starts from the stock configuration"
         + (f" (bash {H}/work_setup/start10/tc_side.sh --go puts the staged text in, after the coordinator's word)" if side == "tc" else ""))
    if side == "vm":
        line("<!-- ENGINE TEXT" in readme and "NOT WRITTEN YET" not in readme, f"{name}/README.md has the engine's text in its marked place",
             "the place between `<!-- ENGINE TEXT` and `<!-- END OF ENGINE TEXT -->` still says NOT WRITTEN YET (or the markers are gone)")
    line(bool((read(f"{D}/prior/README.md") or "").strip()) and os.path.isdir(f"{D}/prior/published"), f"{name}/prior/ (README.md, published/)", "not there")
    if side == "tc":
        there = [f for f in ("journal.md", "log.jsonl", "SUMMARY.txt") if os.path.exists(f"{D}/prior/restoration/{f}")]
        line(len(there) == 3, f"{name}/prior/restoration/ (the rewrite's journal.md, log.jsonl, SUMMARY.txt)",
             f"not there (bash {H}/work_setup/start10/tc_side.sh --go, after the coordinator's word that the rewrite is done)")
    journal = read(f"{D}/journal.md")
    line(not (journal or "").strip(), f"{name}/journal.md starts empty", f"it has {len((journal or '').splitlines())} lines of earlier work")
    # ---- the start state
    same = os.path.exists(f"{D}/config.py") and os.path.exists(f"{D}/start_config.py") and read(f"{D}/config.py") == read(f"{D}/start_config.py")
    line(same, f"{name}/config.py is start_config.py", "the two differ, or one is not there")
    line(bool((read(f"{D}/start_state.txt") or "").startswith("state: ")), f"{name}/start_state.txt", f"not there: the start state was not installed by tools/putstart.sh")
    rc, out, err = sh("bash", f"{H}/tools/checkstart.sh", task, side, "--show", env={**os.environ, **({"HILL_CHECKSTART_ROOT": R} if DRY and R.startswith(f"{H}/work_setup/") else {})}) if not DRY else (0, "PASSED (dry: not asked)", "")
    last = ((out + "\n" + err).strip().split("\n") or [""])[-1]  # the verdict is the last line, on stderr when it is not PASSED
    line(last.startswith("PASSED"), f"{name}: its start state passed its checks" + (f" ({last[8:]})" if last.startswith("PASSED: ") else ""),
         f"{last or err.strip()[-200:]} (bash {H}/tools/checkstart.sh {task} {side}; then bash {H}/tools/checkstart.sh {task} {side} --private none)")
    # ---- the survey
    survey = read(f"{D}/as_written.txt")
    if line(bool((survey or "").strip()), f"{name}/as_written.txt", f"not there (bash {H}/work_setup/start10/survey.sh {task} {side})") and not DRY:
        was = (read(f"{D}/work/as_written.state") or "").split()
        now = [sh("bash", f"{H}/tools/statesum.sh", D)[1].strip(), sh("bash", f"{H}/tools/statesum.sh", D, "compiler")[1].strip()]
        line(was[:2] == now, f"{name}/as_written.txt was made from the state and the compiler as they are now",
             ("the state or the compiler changed since the survey" if was else "work/as_written.state is not there: it is not known what was surveyed") + f" (bash {H}/work_setup/start10/survey.sh {task} {side})")
    # ---- the start row and its snapshot
    rows = []
    for row in (read(f"{D}/log.jsonl") or "").split("\n"):
        try:
            rows.append(json.loads(row))
        except ValueError:
            pass
    official = [r for r in rows if r.get("kind") == "official"]
    if not line(len(official) == 1, f"{name}/log.jsonl has ONE official row, the start row", f"it has {len(official)} official rows" + (f" and {len(rows) - len(official)} other(s)" if len(rows) > len(official) else "")
                + f" (the rows of earlier work are set aside first; then bash {H}/tools/startrows.sh {task}: a TIMED job)"):
        continue
    row = official[0]
    line(len(rows) == 1, f"{name}/log.jsonl holds nothing but the start row", f"{len(rows) - 1} quick look(s) beside it: the log of a climb starts with its start row alone")
    line(bool(row.get("eligible")), f"{name}: the start row counts ({row.get('qps') or 0:,.0f} / {row.get('qps_unsynced') or 0:,.0f} {tasks[task]['unit']}, {str(row.get('utc'))[:16]} UTC)",
         "the start row does NOT count (" + (", ".join(row.get("probes_failed") or []) or "its results are not eager's") + "): a side does not start from a state that fails")
    line(str(row.get("utc", "")) >= "2026-12-04" and (row.get("note") or "").startswith("start: "), f"{name}: the start row is this machine's and is a start row (\"{(row.get('note') or '')[:40]}...\")",
         f"its date is {row.get('utc')} and its note \"{(row.get('note') or '')[:60]}\": not a start row taken here by tools/startrows.sh")
    pair = (f"{row['qps']:,.0f} / {row['qps_unsynced']:,.0f}" if row.get("qps") and row.get("qps_unsynced") else "FAILED")
    block = text.split("<!-- start rows: written by tools/fill_start.py -->")[-1].split("<!-- end of start rows -->")[0] if "<!-- end of start rows -->" in text else ""
    label = {"tc": "`torch.compile`", "vm": "`torch.vm`"}[side]
    line(f"- {label}: {pair}:" in block and "PLACEHOLDER" not in block, f"{task}/TASK.md has this start row ({pair})",
         ("a PLACEHOLDER is still between the markers" if "PLACEHOLDER" in block else f"the line of {label} between the markers is not {pair}") + f" (python3 -I {H}/tools/fill_start.py {task})")
    tree = f"{D}/tree"
    git = ["git", "--no-optional-locks", "-C", tree]
    if not line(os.path.isdir(f"{tree}/.git"), f"{name}/tree has its snapshot repository", "tree/.git is not there: the start row left no snapshot (measure --official makes it)"):
        continue
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": D}
    count = sh(*git, "rev-list", "--count", "HEAD", env=env)[1].strip()
    head = sh(*git, "rev-parse", "HEAD", env=env)[1].strip()
    line(count == "1" and row.get("sha") and head.startswith(str(row.get("sha"))), f"{name}/tree: its one commit is the start row's snapshot ({head[:10]})",
         f"the repository has {count} commit(s), HEAD {head[:10]}, the start row's snapshot is {row.get('sha')}: the start row must be the tree's FIRST commit (python3 -I {H}/tools/retire_startrows.py --to NAME {task}, then the start rows again)")
    dirty = [l for l in sh(*git, "status", "--porcelain", env=env)[1].split("\n") if l.strip()]
    config_same = read(f"{tree}/hill_config.py") == read(f"{D}/config.py")
    line(not dirty and config_same, f"{name}: the tree and config.py are what the start row's snapshot holds",
         (f"{len(dirty)} path(s) of the tree changed since the start row ({'; '.join(d.strip() for d in dirty[:4])}{' ...' if len(dirty) > 4 else ''})" if dirty else "config.py is not the snapshot's hill_config.py")
         + ": what a side starts from must be what its start row measured (take the start row again)")

# ---- the eager reference
eager = None
try:
    eager = json.load(open(f"{T}/eager.json"))
except (OSError, ValueError):
    pass
if line(bool(eager and eager.get("eager_qps_runs")), f"{task}/eager.json (the task's one eager reference)", f"not there (bash {H}/tools/startrows.sh {task} takes it first: a TIMED job)"):
    line(str(eager.get("utc", "9")) >= "2026-12-04", f"{task}/eager.json is this machine's ({str(eager.get('utc'))[:16]} UTC)", f"its date is {eager.get('utc')}")

# ---- the checks
acc = f"{T}/acc"
need = [f"{k}.py" for k in tasks[task]["check_kinds"]] + ["after.py", "run_all.sh", "run_checks.py", "verdict.py", "states.py"]
gone = [f for f in need if not os.path.exists(f"{acc}/{f}")]
line(not gone, f"{task}/acc: the announced checks' scripts and the checks after the deadline ({', '.join(need)})", f"not there: {', '.join(gone)}")
for f in ("check", "check.py", "measure", "measure.py", "run", "tools/accjob.sh", "tools/guard.py", "tools/idle_context.py", "machine/gpu_excl.sh", "machine/gpu_shared.sh"):
    if not os.path.exists(f"{H}/{f}"):
        bad(f"{f}", "not there")
announced = [p for p in glob.glob(f"{T}/programs/*.py") if not os.path.basename(p).startswith("_")]
line(len(announced) == 91, f"{task}/programs: the 91 announced programs", f"{len(announced)} programs are there")
gone = [f for f in ("run.py", "states.py", "one.py", "pc_adapters.py", "pc_settings.py") if not os.path.exists(f"{H}/tools/programs/{f}")]
line(not gone, "tools/programs (run.py, states.py and what they import)", f"not there: {', '.join(gone)}")
try:
    mode = stat.S_IMODE(os.stat(P).st_mode)
except OSError:
    mode = None
if mode is None:
    bad(f"the private directory {P}", "not there")
elif mode & 0o700 != 0o700:
    bad(f"the private directory {P} can be looked at", f"it is closed (mode {mode:o}): open it (chmod 700 {P}) so that its content can be checked; start.sh closes it")
else:
    private = [p for p in glob.glob(f"{P}/programs/*.py") if not os.path.basename(p).startswith("_")]
    gone = [f for f in ("run_programs.py", "run_states.py") if not os.path.exists(f"{P}/{f}")]
    line(len(private) == 124 and not gone, f"the private directory {P}: its 124 programs, run_programs.py, run_states.py (it is open, mode {mode:o}: start.sh closes it)",
         f"{len(private)} programs" + (f"; not there: {', '.join(gone)}" if gone else ""))
gone = [f for f in ("tools/after.sh", "tools/audit.py", "tools/tokens.py", "tools/watch_pair.py", "tools/watch_loop.sh", "start.sh") if not os.path.exists(f"{H}/{f}")]
line(not gone, "the chain after the deadline and the watch (tools/after.sh, audit.py, tokens.py, watch_pair.py, watch_loop.sh; start.sh)", f"not there: {', '.join(gone)}")

# ---- the machine
if os.path.isdir(f"{R}/queue"):
    rc, out, err = sh("python3", "-I", f"{H}/tools/gpuq.py", "status")
    first = (out.split("\n") or [""])[0]
    line("running" in first and "NOT running" not in first, "the queue's server runs", f"{first or err.strip()[-200:]} (start.sh starts it; by hand: nohup python3 -I {H}/tools/gpuq.py serve > /dev/null 2>&1 &)")
    jobs = [l.strip() for l in out.split("\n")[1:] if l.strip() and l.strip() != "empty"]
    line(not jobs, "the queue is empty", f"{len(jobs)} job(s) in it ({'; '.join(' '.join(j.split()[:3]) for j in jobs[:4])}): a start beside them is a disturbed start")
else:
    bad("the queue", f"{R}/queue is not there (the server has never run here; start.sh starts it)")
if DRY:
    print("--       (HILL_DRY: cores, GPU and throttling are not looked at)")
else:
    def span(text):
        a, _, b = text.partition("-")
        return set(range(int(a), int(b or a) + 1))
    watched = {}
    for what, text in (("a timing core", cores["timed"]), (f"side tc's core", cores[task]["tc"]), (f"side vm's core", cores[task]["vm"])):
        for c in span(text):
            watched[c] = what
            try:
                twin = [int(x) for x in open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip().replace("-", ",").split(",") if int(x) != c]
            except (OSError, ValueError):
                twin = []
            for t_ in twin:
                watched.setdefault(t_, f"the hyperthread of {what} {c}")
    rc, out, err = sh("ps", "-eo", "psr,pcpu,pid,comm", "--sort=-pcpu")
    busy = []
    for row in out.split("\n")[1:]:
        parts = row.split(None, 3)
        if len(parts) == 4 and float(parts[1]) > BUSY and int(parts[0]) in watched:
            busy.append(f"{parts[3]} (pid {parts[2]}, {parts[1]}% on core {parts[0]}: {watched[int(parts[0])]})")
    line(not busy, f"nothing busy (over {BUSY:g}%) on the timing cores {cores['timed']}, the sides' cores {cores[task]['tc']} and {cores[task]['vm']}, or their hyperthreads",
         "; ".join(busy[:6]) + (f"; and {len(busy) - 6} more" if len(busy) > 6 else ""))
    rc, out, err = sh("bash", f"{H}/machine/holders.sh")
    held = [l.strip() for l in out.split("\n") if l.strip()]
    line(rc == 0, "the machine's GPU lock is free: nobody holds it or waits for it (no test lane of the machine's other work, no job outside the queue)",
         f"{len(held)} line(s) of bash {H}/machine/holders.sh: " + "; ".join(h[:110] for h in held[:3]) + (" ..." if len(held) > 3 else "")
         + ": a timed job waits for every shared holder (5 to 15 minutes on 5 December), and untimed jobs then wait behind it")
    rc, out, err = sh("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
    apps = [l.strip() for l in out.split("\n") if l.strip()]
    line(rc == 0 and not apps, "no process on the GPU", (f"{len(apps)} process(es): {'; '.join(apps[:4])}" if rc == 0 else f"nvidia-smi failed: {(err or out).strip()[-160:]}"))

    def throttled():
        for row in (read("/sys/fs/cgroup/cpu.stat") or "").split("\n"):
            if row.startswith("nr_throttled "):
                return int(row.split()[1])
        return None
    a = throttled()
    time.sleep(2)
    b = throttled()
    line(a is not None and b == a, "the container was not over its CPU quota in the last two seconds", f"{(b or 0) - (a or 0)} throttled period(s) in two seconds: other work of this machine uses the quota, and a row taken now would say disturbed" if a is not None else "cpu.stat could not be read")
print(f"preflight10: {task}: " + ("CLEAN: everything the start needs is there" if not missing else f"{missing} MISSING"))
sys.exit(1 if missing else 0)
PY
