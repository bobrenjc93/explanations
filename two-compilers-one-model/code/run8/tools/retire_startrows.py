"""retire_startrows.py [--to NAME] TASK...: a task's start rows are SET ASIDE (moved to
work_setup/startrows_set_aside/NAME/TASK/: eager.json, each side's log.jsonl, states/, out/), so that
tools/startrows.sh TASK takes the eager reference and both start rows again: for rows that say disturbed (a
process on the timing cores' hyperthreads 96-103, throttling), rows taken beside another task's, rows of another
setting. NAME: why or when (default: the UTC time). Nothing is deleted; as_written.txt (the survey) stays; TASK.md
keeps the old rows until startrows.sh has written the new ones. Refuses a task that has started.
Each side's snapshot repository (tree/.git) is set aside with them: the start row that is taken again is then the
tree's FIRST commit, which is what a side's changes are read against (and a start state installed behind this,
tools/putstart.sh, is that commit, not a change on top of the row before).
From hill7 (work_setup/retire_startrows.py, which set aside the rows taken without the frame chunk kept): the same
but for the path, where the rows go, and the repository."""
import os, shutil, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
TO = time.strftime("%m%d_%H%M%S", time.gmtime())
if args[:1] == ["--to"]:  # a name for the directory they are moved to
    TO, args = args[1], args[2:]
if not args or "/" in TO or TO.startswith("."):
    sys.exit("retire_startrows.py [--to NAME] TASK...")
for task in args:
    T, K = f"{H}/{task}", f"{H}/work_setup/startrows_set_aside/{TO}/{task}"
    if not os.path.isdir(f"{T}/tc") or not os.path.isdir(f"{T}/vm"):
        sys.exit(f"{task} is not a task that has been set up")
    if os.path.exists(K) and os.listdir(K):
        sys.exit(f"{K} is not empty: name another directory with --to")
    if os.path.exists(f"{T}/start_time"):
        sys.exit(f"{task} has started")
    os.makedirs(K, exist_ok=True)
    moves = [(f"{T}/eager.json", f"{K}/eager.json")]
    for side in ("tc", "vm"):
        moves += [(f"{T}/{side}/log.jsonl", f"{K}/{side}_log.jsonl"), (f"{T}/{side}/states", f"{K}/{side}_states"), (f"{T}/{side}/out", f"{K}/{side}_out"),
                  (f"{T}/{side}/tree/.git", f"{K}/{side}_tree_git")]
    for src, dest in moves:
        if os.path.lexists(src):
            shutil.move(src, dest)
            print(f"moved {src} -> {dest}")
    for side in ("tc", "vm"):
        os.makedirs(f"{T}/{side}/out", exist_ok=True)
    print(f"{task}: set aside in {K}; take them again (a quiet machine, one task at a time): nohup bash {H}/tools/startrows.sh {task} > {T}/work/startrows.out 2>&1 &")
