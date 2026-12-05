#!/bin/bash
# dry_shared.sh COMMAND...: an UNTIMED job of a dry run: /home/dev/local/cfgloop/r28/gpu_shared.sh on the lock of the
# dry run ($HILL_DRY_LOCKDIR, a directory under work_dry/), never the machine's.
# New in hill7 (hill6 had no dry lock). Differs from the machine's script in the two paths and in the look at
# gpu_want/, which is every HILL_DRY_SHARED_POLL seconds (the machine's: 5) so that time can be compressed.
case "$HILL_DRY_LOCKDIR" in /home/dev/local/hill10/work_dry/?*) ;; *) echo "dry_shared.sh: HILL_DRY_LOCKDIR is a directory under /home/dev/local/hill10/work_dry/" >&2; exit 2;; esac
L=$HILL_DRY_LOCKDIR/gpu_timed.lock
W=$HILL_DRY_LOCKDIR/gpu_want
mkdir -p "$W"
: >> "$L"
while [ -n "$(find "$W" -type f -mmin -30 -print -quit 2>/dev/null)" ]; do
    sleep ${HILL_DRY_SHARED_POLL:-5}
done
exec flock -s "$L" "$@"
