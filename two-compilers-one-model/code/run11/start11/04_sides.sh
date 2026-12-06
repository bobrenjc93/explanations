#!/bin/bash
# 04_sides.sh TASK: the sides' trees of a task of the eleventh climb, by the harness's own tool (tools/overlay.py)
# and the tenth's steps (hill10/work_setup/restore10/10_task_sides.sh), from work_setup/start11/build_src
# (03_build_src.sh says what that view is today: the checkout at 05f24e59a11, the build 18d3510's).
#   seq2seq tc    THE BUILD'S STOCK torch: the overlay with the 16 files under torch/ that 05f24e59a11 changed put
#                 back as 18d3510f602 has them (stock_18d3510/). It must equal hill10/generate/tc/tree, the stock
#                 overlay of 4 December, file for file (compare_trees.py).
#   seq2seq vm    THE PULL REQUEST'S HEAD (05f24e59a11): the overlay as it is (the package's Python: its default
#                 passes, its library, its skill text), the engine's crate from the checkout's torch/_rust in
#                 tree/engine/torch/_rust, the tests and the crate of passes from the checkout's test/; the engine's
#                 LIBRARY is built by 06_build_engine.sh with the side's own build_rs.sh (the overlay links the
#                 build's, which is 18d3510's engine). It must equal /home/dev/local/cfgloop/r29/merge/tree.
#   seq2seq base  as vm's tree before its build (measure.py's `base`: both compilers' stock for this task in one
#                 tree; nobody changes it); its engine library is a copy of vm's, put there by 06_build_engine.sh.
#   llm tc, base  the build's stock torch (as seq2seq tc). tc's state comes by tools/putstart.sh (07_llm_tc_start.sh).
#   llm vm        NOT made here: 05_llm_vm_tree.sh (a copy of the recorded state's tree).
set -e
. /home/dev/local/hill11/work_setup/start11/sides_lib.sh
S=$H/work_setup/start11
TASK=${1:?04_sides.sh TASK}
export HILL_BUILD_SRC=$S/build_src
REPO=$HILL_BUILD_SRC/repo
grep -q "\"$TASK\"" $H/tasks.json || { echo "$TASK is not in tasks.json"; exit 2; }
for side in tc vm base; do
  [ $TASK = llm ] && [ $side = vm ] && continue
  D=$H/$TASK/$side
  [ -e $D/tree ] && { echo "$D/tree exists"; exit 1; }
  mkdir -p $D/out $D/work $D/cache
  python3 -I $H/tools/overlay.py $D/tree
  boot $D/boot $D/tree
  if [ $side = tc ] || [ $TASK = llm ]; then   # the build's stock torch
    (cd $S/stock_18d3510 && find torch -type f | while read f; do cp $f $D/tree/$f; done)
    echo "$D/tree: $(cd $S/stock_18d3510 && find torch -type f | wc -l) files put back as 18d3510f602 has them"
  fi
done
[ $TASK = llm ] && { empty_reusable $H/$TASK/tc/tree; mkdir -p $H/$TASK/tc/tests; ln -sfn /home/dev/local/g/pytorch/test $H/$TASK/tc/tests/test; echo "$TASK: tc, base made"; exit 0; }
for side in tc vm; do empty_reusable $H/$TASK/$side/tree; done
mkdir -p $H/$TASK/tc/tests; ln -sfn /home/dev/local/g/pytorch/test $H/$TASK/tc/tests/test   # the test files of the checkout (test/dynamo, test/inductor: the same at both commits)
D=$H/$TASK/vm
mkdir -p $D/tree/test $D/tree/rust $D/tree/engine/torch
cp $REPO/test/test_vm.py $REPO/test/test_vm_modes.py $REPO/test/test_vm_gate.py $REPO/test/test_rust.py $D/tree/test/
rsync -a --exclude=target $REPO/test/vm_passes $D/tree/test/
rsync -a --exclude=target $REPO/torch/_rust $D/tree/engine/torch/
rsync -a --exclude=target $REPO/test/vm_passes/ $D/tree/rust/passes/
sed -i 's#path = "../../torch/_rust/sdk"#path = "../../engine/torch/_rust/sdk"#' $D/tree/rust/passes/Cargo.toml
grep -q 'path = "../../engine/torch/_rust/sdk"' $D/tree/rust/passes/Cargo.toml
build_scripts $TASK
echo "$TASK: tc, vm, base made (vm's engine library: 06_build_engine.sh)"
