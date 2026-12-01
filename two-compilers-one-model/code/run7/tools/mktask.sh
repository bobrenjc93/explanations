#!/bin/bash
# mktask.sh TASK: the task's own harness files under hill7/TASK: bench.py, TASK.md (and for generate stock.py,
# task_common.py), tools/mktree.py, and acc/ (the checks). Called by `setup.sh task TASK`; refuses once TASK has started.
# New in hill7: hill6's task directories had these files by hand. bench.py and TASK.md are hill7's own (tasksrc/TASK:
# bench.py in phases, TASK.md with the new commands); acc/ is taken BY REFERENCE, when this runs, from
# $HILL_ACC_SRC/TASK/acc (default <the experiment>): every *.py and *.sh there but the three GPU wrappers, with
# the experiment's path rewritten (hill6 -> hill7), its links made again as they are, and the three wrappers
# (gpu, gpu_timed, gpu_lane) written new: one line each that hands the job to the queue (tools/accjob.sh).
H=<the experiment>
A=${HILL_ACC_SRC:-<the experiment>}
TASK=${1:?mktask.sh TASK}
T=$H/$TASK
[ -d $H/tasksrc/$TASK ] && grep -q "\"$TASK\"" $H/tasks.json || { echo "mktask: no tasksrc/$TASK, or $TASK is not in tasks.json"; exit 2; }
[ -e $T/start_time ] && { echo "mktask: $TASK has started"; exit 1; }
# A task that is new in hill7 (train) has its checks' scripts in tasksrc/TASK/acc: they are taken from there.
[ -d $H/tasksrc/$TASK/acc ] && ls $H/tasksrc/$TASK/acc/*.py > /dev/null 2>&1 && A=$H/tasksrc && ACC=$H/tasksrc/$TASK/acc
ACC=${ACC:-$A/$TASK/acc}
[ -d $ACC ] || { echo "mktask: $ACC is not there (HILL_ACC_SRC names the experiment the checks' scripts are taken from)"; exit 2; }
mkdir -p $T/tools $T/acc/out $T/work
for f in $H/tasksrc/$TASK/*.py $H/tasksrc/$TASK/TASK.md; do cp "$f" $T/; done
cp $H/tasksrc/$TASK/tools/mktree.py $T/tools/mktree.py
N=0
for f in $ACC/*.py $ACC/*.sh; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  sed -e "s#<the experiment>#<the experiment>#g" "$f" > $T/acc/$(basename "$f")
  [ -x "$f" ] && chmod +x $T/acc/$(basename "$f")
  N=$((N + 1))
done
for l in $ACC/*; do   # links (yolov3: acc/dl, the weights and images of the checks)
  [ -L "$l" ] && ln -sfn "$(readlink "$l")" $T/acc/$(basename "$l")
done
for w in gpu gpu_timed gpu_lane; do
  printf '#!/bin/bash\n# %s COMMAND...: a GPU job of the checks of task %s, through the queue (tools/accjob.sh says how).\n# Changed from hill6: it took TASK/gpu.lock and the machine'"'"'s lock itself.\nexec <the experiment>/tools/accjob.sh %s %s "$@"\n' $w $TASK $w $TASK > $T/acc/$w
  chmod +x $T/acc/$w
done
LEFT=$(grep -l "hill6" $T/acc/*.py $T/acc/*.sh 2>/dev/null | wc -l)
echo "$TASK: bench.py, TASK.md, tools/mktree.py from tasksrc/$TASK; acc/: $N scripts from $ACC, 3 wrappers written; scripts that still name hill6: $LEFT"
