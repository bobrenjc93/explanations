#!/bin/bash
# gpu_shared.sh COMMAND...: an UNTIMED job: COMMAND with the GPU shared, under the shared lock of this directory.
# WRITTEN NEW for hill10 (the restore of 4 December): see gpu_excl.sh. This one is tools/dry_shared.sh with what its
# header says it differs in put back: the two paths are this directory's, and the look at gpu_want/ is every 5 s.
# While a timed job has a file in gpu_want/ (younger than 30 minutes) it waits: the timed job goes first.
# hill11: a copy; the two paths are still the tenth's directory, THE MACHINE'S lock (gpu_excl.sh says why).
L=/home/dev/local/hill10/machine/gpu_timed.lock   # THE MACHINE'S lock (not a file of hill11: work_setup/start11/02_lock.sh says why)
W=/home/dev/local/hill10/machine/gpu_want
mkdir -p "$W"
: >> "$L"
while [ -n "$(find "$W" -type f -mmin -30 -print -quit 2>/dev/null)" ]; do
    sleep 5
done
exec flock -s "$L" "$@"
