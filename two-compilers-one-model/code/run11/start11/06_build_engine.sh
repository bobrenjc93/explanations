#!/bin/bash
# 06_build_engine.sh TASK [CORES]: builds side vm's engine library with the side's OWN build_rs.sh (and the crate of
# passes with its build_pass.sh), on the SETUP's cores (default 80-85) and not on the side's: the script is not
# changed, a copy with the cores replaced is run. Leaves TASK/vm/target_engine and target (what the side's next
# build goes on from) and the library in the tree; for seq2seq also copies the library into base/tree.
set -e
H=/home/dev/local/hill11
TASK=${1:?06_build_engine.sh TASK [CORES]}; MINE=${2:-80-85}
D=$H/$TASK/vm
OWN=$(python3 -I -c "import json; print(json.load(open('$H/cores.json'))['$TASK']['vm'])")
for s in build_rs.sh build_pass.sh; do
  grep -q "taskset -c $OWN " $D/$s || { echo "$D/$s does not pin to $OWN"; exit 1; }
  sed "s/taskset -c $OWN /taskset -c $MINE /" $D/$s > $D/work/setup_$s
done
SO=$D/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so
[ -L $SO ] && echo "before: the library is the overlay's link to $(readlink $SO)" || echo "before: $(sha256sum $SO | cut -c1-16) (a file of the tree)"
T0=$(date +%s)
taskset -c $MINE python3 -I $H/tools/guard.py 32 2400 bash $D/work/setup_build_rs.sh
echo "build_rs: $(( $(date +%s) - T0 )) s; after: $(sha256sum $SO | cut -c1-16), $(stat -c %s $SO) bytes"
T0=$(date +%s)
taskset -c $MINE python3 -I $H/tools/guard.py 32 1200 bash $D/work/setup_build_pass.sh
echo "build_pass: $(( $(date +%s) - T0 )) s"
rm -f $D/work/setup_build_rs.sh $D/work/setup_build_pass.sh
if [ $TASK = seq2seq ]; then
  B=$H/$TASK/base/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so
  cp $SO $B.new && mv -f $B.new $B
  echo "base: the same library ($(sha256sum $B | cut -c1-16))"
fi
