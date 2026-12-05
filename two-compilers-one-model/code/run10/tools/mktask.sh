#!/bin/bash
# mktask.sh TASK: the task's own harness files under hill9/TASK: bench.py, TASK.md (and for generate and train stock.py,
# task_common.py), tools/mktree.py, acc/ (the checks) and programs/ (the announced part of the programs check).
# Called by `setup.sh task TASK`; refuses once TASK has started.
# New in hill7 (hill6's task directories had these files by hand). bench.py and TASK.md are the harness's own
# (tasksrc/TASK); acc/ is taken BY REFERENCE, when this runs, from $HILL_ACC_SRC/TASK/acc: every *.py and *.sh there
# (the three GPU wrappers have no such ending and are not taken), with the experiment's path rewritten, its links made
# again as they are, and the three wrappers (gpu, gpu_timed, gpu_lane) written new: one line each that hands the job
# to the queue (tools/accjob.sh).
# Changed from hill8: the default HILL_ACC_SRC is the experiment before this one (the line `A=` below; hill8 took llm's, generate's and yolov3's
# scripts from hill7; hill9 takes hill8's copies AS THEY ARE WHEN THIS RUNS, so what the eighth climb's checks
# corrected in them comes along), and the path rewritten is that experiment's (hill8 -> hill9; every path in those
# scripts has the form /home/dev/local/hillN/...). train's are still the harness's own (tasksrc/train/acc).
# hill10 (the tenth climb): no earlier experiment's directory exists on its machine; llm's checks were written
# again there (tasksrc/llm/acc; docs/LLM_CHECKS.md).
# NEW: (1) TASK/programs/ is tasksrc/programs/ (the announced programs and their README: the same files for every
# task); (2) acc/verdict.py gets the programs check (tools/programs/patch_verdict.py: a state that fails it is
# `fail`; it refuses, loudly, a verdict.py it does not know); (3) acc/run_checks.py tells a job that the memory
# guard stopped for the CONTAINER's memory from a job that ran (tools/patch_run_checks.py: no result, still to
# run; yolov3's run_checks.py is of an older form and is left as it is, with a line that says so).
# (9c) (4) acc/verdict.py compares a source's long gate tests with its starting source's over all four shards
# TOGETHER (tools/patch_verdict_shards.py: shard by shard, a source that adds a test class was struck for tests its
# starting source fails too); (5) acc/after.py, the speed check, creates and releases an idle CUDA context before
# every timed block (tools/patch_after.py, tools/idle_context.py: as measure.py does before a process's first take).
# Run again after TASK.md's source changed, it writes TASK/TASK.md WITHOUT the start rows:
# `python3 -I tools/fill_start.py TASK` puts them back (start.sh refuses without).
H=/home/dev/local/hill10
A=${HILL_ACC_SRC:-/home/dev/local/hill9}
FROM=$A   # the experiment whose path the scripts name
TASK=${1:?mktask.sh TASK}
T=$H/$TASK
[ -d $H/tasksrc/$TASK ] && grep -q "\"$TASK\"" $H/tasks.json || { echo "mktask: no tasksrc/$TASK, or $TASK is not in tasks.json"; exit 2; }
[ -e $T/start_time ] && { echo "mktask: $TASK has started"; exit 1; }
# A task that was new in hill7 (train) has its checks' scripts in tasksrc/TASK/acc: they are taken from there.
[ -d $H/tasksrc/$TASK/acc ] && ls $H/tasksrc/$TASK/acc/*.py > /dev/null 2>&1 && A=$H/tasksrc && ACC=$H/tasksrc/$TASK/acc
ACC=${ACC:-$A/$TASK/acc}
[ -d $ACC ] || { echo "mktask: $ACC is not there (HILL_ACC_SRC names the experiment the checks' scripts are taken from)"; exit 2; }
mkdir -p $T/tools $T/acc/out $T/work
for f in $H/tasksrc/$TASK/*.py $H/tasksrc/$TASK/TASK.md; do cp "$f" $T/; done
cp $H/tasksrc/$TASK/tools/mktree.py $T/tools/mktree.py
N=0
for f in $ACC/*.py $ACC/*.sh; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  sed -e "s#$FROM#$H#g" "$f" > $T/acc/$(basename "$f")
  [ -x "$f" ] && chmod +x $T/acc/$(basename "$f")
  N=$((N + 1))
done
for l in $ACC/*; do   # links (yolov3: acc/dl, the weights and images of the checks)
  [ -L "$l" ] && ln -sfn "$(readlink "$l")" $T/acc/$(basename "$l")
done
for w in gpu gpu_timed gpu_lane; do
  printf '#!/bin/bash\n# %s COMMAND...: a GPU job of the checks of task %s, through the queue (tools/accjob.sh says how).\n# Changed from hill6: it took TASK/gpu.lock and the machine'"'"'s lock itself.\nexec /home/dev/local/hill10/tools/accjob.sh %s %s "$@"\n' $w $TASK $w $TASK > $T/acc/$w
  chmod +x $T/acc/$w
done
LEFT=$(grep -l "$(basename $FROM)\b" $T/acc/*.py $T/acc/*.sh 2>/dev/null | wc -l)
python3 -I -B $H/tools/programs/patch_verdict.py $T/acc/verdict.py || { echo "mktask: $TASK: acc/verdict.py does NOT judge the programs check: correct it before any start"; exit 1; }
python3 -I -B $H/tools/patch_verdict_shards.py $T/acc/verdict.py || { echo "mktask: $TASK: acc/verdict.py still compares the long tests SHARD BY SHARD (tools/patch_verdict_shards.py says what that strikes): correct it before any start"; exit 1; }
python3 -I -B $H/tools/patch_run_checks.py $T/acc/run_checks.py; RC=$?   # a job the memory guard stops for the container's memory is not a run (3: a form it does not know: said, and on)
[ $RC = 0 ] || [ $RC = 3 ] || { echo "mktask: $TASK: acc/run_checks.py could not be patched"; exit 1; }
python3 -I -B $H/tools/patch_after.py $T/acc/after.py || { echo "mktask: $TASK: acc/after.py, the speed check, does NOT make the idle context before its timed blocks (tools/patch_after.py): correct it before any start"; exit 1; }
mkdir -p $T/programs
M=0
for f in $H/tasksrc/programs/*.py $H/tasksrc/programs/README.md $H/tasksrc/programs/EXCLUDED.txt; do   # EXCLUDED.txt: programs taken out by the bar on this climb's build, where there are any
  [ -f "$f" ] && cp "$f" $T/programs/ && M=$((M + 1))
done
echo "$TASK: bench.py, TASK.md, tools/mktree.py from tasksrc/$TASK; acc/: $N scripts from $ACC, 3 wrappers written; scripts that still name $(basename $FROM): $LEFT; programs/: $M files from tasksrc/programs"
