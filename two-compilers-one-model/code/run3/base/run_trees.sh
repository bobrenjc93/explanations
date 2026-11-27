#!/bin/bash
# run_trees.sh: torch.vm with its default passes and Inductor() on two other trees of the same engine, read in
# place: the engine on the day before the core refactoring began, and the newest tested tree (local.env says where).
H=/home/dev/local/hill3
. $H/local.env
for pair in "vm_inductor_before:$HILL_TREE_BEFORE" "vm_inductor_newest:$HILL_TREE_NEWEST"; do
  name=${pair%%:*}; tree=${pair#*:}
  echo "== $(date -u +%T) $name"
  $H/measure base --name $name --config $H/base/configs/vm_inductor.py --boot $tree/boot --foreign-tree
done
echo "== $(date -u +%T) done"
touch $H/base/run_trees.done
