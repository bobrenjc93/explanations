#!/bin/bash
# 01_skeleton.sh: the eleventh climb's harness files, from the tenth's (READ there, written here). Run once, by the
# setup agent, 5 December 2026. What it copies: the harness's own programs and texts (run, measure, check, start.sh,
# RULES.md, KEEP_CHUNKS, tools/, machine/'s scripts, tasksrc/llm, tasksrc/programs, build/, cargo-home/); NOT a
# result of the tenth climb (no task directory, queue/, work_*/, docs/, prompt_*.txt, __pycache__).
# Every text file's /home/dev/local/hill10 becomes /home/dev/local/hill11 (as tools/mktask.sh's header says the
# earlier setups did), WITH ONE EXCEPTION, put back by 02_lock.sh: the machine's GPU lock and its gpu_want/ stay
# /home/dev/local/hill10/machine/{gpu_timed.lock,gpu_want}, where every other work of this machine takes them.
set -e
A=/home/dev/local/hill10
H=/home/dev/local/hill11
[ -e $H/run ] && { echo "$H/run exists: the skeleton is there"; exit 1; }
mkdir -p $H/tools $H/machine $H/tasksrc $H/docs
for f in run measure measure.py check check.py start.sh RULES.md KEEP_CHUNKS; do cp -p $A/$f $H/$f; done
rsync -a --exclude=__pycache__ $A/tools/ $H/tools/
for f in cuinit.py gpu_excl.sh gpu_shared.sh holders.sh tb_guard_copy.py; do cp -p $A/machine/$f $H/machine/$f; done
rsync -a --exclude=__pycache__ $A/tasksrc/llm $A/tasksrc/programs $H/tasksrc/
mv $H/tools/preflight10.sh $H/tools/preflight11.sh
N=0
for f in $(grep -rIl "/home/dev/local/hill10" $H --exclude-dir=build --exclude-dir=cargo-home --exclude-dir=work_setup); do
  sed -i 's#/home/dev/local/hill10#/home/dev/local/hill11#g' "$f"; N=$((N + 1))
done
echo "path rewritten in $N files"
grep -rIl "hill10" $H --exclude-dir=build --exclude-dir=cargo-home --exclude-dir=work_setup | sort > $H/work_setup/start11/logs/still_say_hill10.txt
echo "files that still say hill10 in some other form (comments, names): $(wc -l < $H/work_setup/start11/logs/still_say_hill10.txt) (logs/still_say_hill10.txt)"
