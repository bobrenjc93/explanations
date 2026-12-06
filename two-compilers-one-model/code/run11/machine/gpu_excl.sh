#!/bin/bash
# gpu_excl.sh COMMAND...: a TIMED job: COMMAND alone on the GPU, under the exclusive lock of this directory.
# WRITTEN NEW for hill10 (the restore of 4 December): the ninth climb's queue (tools/gpuq.py) took the machine's lock
# through /home/dev/local/cfgloop/r28/gpu_excl.sh, a script of the machine's other work that was not published and
# that the restore may neither read nor write beside. This one is tools/dry_excl.sh with what its header says it
# differs in put back: the two paths are this directory's, and its file in gpu_want/ is removed (the dry script
# moves it to gpu_want_gone/).
# hill11 (the eleventh climb): a COPY of the tenth's script, and the two paths below are STILL THE TENTH'S directory: that
# file is the lock every work of this machine takes (through /home/dev/local/hill10/machine/gpu_excl.sh and
# gpu_shared.sh), so "alone on the GPU" holds against the machine's other work too, as far as it takes the lock
# (measure.py's look at the machine names what else runs there). A lock file of hill11's own would be known to nobody.
L=/home/dev/local/hill10/machine/gpu_timed.lock   # THE MACHINE'S lock (not a file of hill11: work_setup/start11/02_lock.sh says why)
W=/home/dev/local/hill10/machine/gpu_want
mkdir -p "$W"
f="$W/$$"
touch "$f"
trap 'rm -f -- "$f"' EXIT
exec 9>>"$L"
flock -x 9
rm -f -- "$f"
"$@"
