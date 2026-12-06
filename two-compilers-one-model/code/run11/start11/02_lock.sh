#!/bin/bash
# 02_lock.sh: THE MACHINE'S GPU LOCK STAYS WHERE THE MACHINE HAS IT. Run once after 01_skeleton.sh.
# The lock that "alone on the GPU" means anything by is /home/dev/local/hill10/machine/gpu_timed.lock with its
# gpu_want/: every other work of this machine takes it there (their briefs name
# /home/dev/local/hill10/machine/gpu_shared.sh and gpu_excl.sh). 01_skeleton.sh's path rewrite gave the eleventh
# climb a lock file of its own, which nobody else would know: its timed rows would run beside others' GPU jobs.
# So: hill11/machine/gpu_excl.sh and gpu_shared.sh are the tenth's scripts with the tenth's two paths (L, W), and
# tools/gpuq.py's WANT is the same directory; holders.sh reads that lock and knows both directories' scripts.
set -e
H=/home/dev/local/hill11
M=/home/dev/local/hill10/machine
sed -i -e "s#^L=/home/dev/local/hill11/machine/gpu_timed.lock#L=$M/gpu_timed.lock   \# THE MACHINE'S lock (not a file of hill11: work_setup/start11/02_lock.sh says why)#" \
       -e "s#^W=/home/dev/local/hill11/machine/gpu_want#W=$M/gpu_want#" $H/machine/gpu_excl.sh $H/machine/gpu_shared.sh
sed -i -e "s#else \"/home/dev/local/hill11/machine/gpu_want\"  \# where EXCL keeps its file while it waits#else \"$M/gpu_want\"  \# where EXCL keeps its file while it waits (THE MACHINE'S: hill11/machine/gpu_excl.sh)#" $H/tools/gpuq.py
grep -q "^L=$M/gpu_timed.lock" $H/machine/gpu_excl.sh && grep -q "^W=$M/gpu_want" $H/machine/gpu_excl.sh
grep -q "^L=$M/gpu_timed.lock" $H/machine/gpu_shared.sh && grep -q "^W=$M/gpu_want" $H/machine/gpu_shared.sh
grep -q "else \"$M/gpu_want\"" $H/tools/gpuq.py
echo "lock paths: the machine's ($M)"
