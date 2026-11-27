#!/bin/bash
# setup_old.sh: the tree the second climb started from (the first snapshot of its torch.vm side: the Python of
# torch and the engine library of that day), with its links to compiled libraries pointed at the binaries that
# climb kept (hill2/build_api15). For measuring that climb's starting configurations again on today's machine.
set -e
H=/home/dev/local/hill3
OLD=/home/dev/local/hill2
D=$H/base/old
FIRST=$(git -C $OLD/vm/tree rev-list --max-parents=0 HEAD)
mkdir -p $D/tree $D/boot
git -C $OLD/vm/tree archive $FIRST torch | tar -x -C $D/tree
for name in lib _C.cpython-312-x86_64-linux-gnu.so; do
  ln -sfn $OLD/build_api15/$name $D/tree/torch/$name
done
cat > $D/boot/sitecustomize.py <<PY
import sys
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
sys.path.insert(0, "$D/tree")
PY
cp $OLD/tc/start_config.py $H/base/configs/run2_tc_start.py
cp $OLD/vm/start_config.py $H/base/configs/run2_vm_start.py
echo "$FIRST" > $D/snapshot.txt
echo "old tree made from $FIRST"
