#!/bin/bash
# run_all.sh [NAME...]: today's reference measurements (deliverable A), one configuration after another, each three
# processes through measure.py (rows in base/log.jsonl).
H=/home/dev/local/hill3
names=("$@"); [ ${#names[@]} -eq 0 ] && names=(tc_dashboard vm_inductor vm_fast vm_default eager tc_run2_final)
for name in "${names[@]}"; do
  boot=$H/base/boot; [ $name = tc_run2_final ] && boot=$H/base/replay_tc/boot
  echo "== $(date -u +%T) $name"
  $H/measure base --name $name --config $H/base/configs/$name.py --boot $boot
done
echo "== $(date -u +%T) done"
touch $H/base/run_all.done
