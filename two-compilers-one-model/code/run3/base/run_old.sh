#!/bin/bash
# run_old.sh: after run_all.sh is done, the second climb's two starting configurations on the build that climb
# ran on (base/old, made by setup_old.sh), measured again on today's machine.
H=/home/dev/local/hill3
n=0; until [ -e $H/base/run_all.done ] || [ $n -ge 400 ]; do sleep 15; n=$((n+1)); done
for name in run2_tc_start run2_vm_start; do
  echo "== $(date -u +%T) $name"
  $H/measure base --name $name --config $H/base/configs/$name.py --boot $H/base/old/boot
done
echo "== $(date -u +%T) done"
touch $H/base/run_old.done
