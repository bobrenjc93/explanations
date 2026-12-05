#!/bin/bash
# dry_excl.sh COMMAND...: a TIMED job of a dry run: /home/dev/local/cfgloop/r28/gpu_excl.sh on the lock of the dry
# run ($HILL_DRY_LOCKDIR, a directory under work_dry/), never the machine's.
# New in hill7 (hill6 had no dry lock). Differs from the machine's script in the two paths, and its file in gpu_want/
# is moved out (to gpu_want_gone/) where the machine's script removes it.
case "$HILL_DRY_LOCKDIR" in /home/dev/local/hill10/work_dry/?*) ;; *) echo "dry_excl.sh: HILL_DRY_LOCKDIR is a directory under /home/dev/local/hill10/work_dry/" >&2; exit 2;; esac
L=$HILL_DRY_LOCKDIR/gpu_timed.lock
W=$HILL_DRY_LOCKDIR/gpu_want
G=$HILL_DRY_LOCKDIR/gpu_want_gone
mkdir -p "$W" "$G"
f="$W/$$"
touch "$f"
trap '[ -e "$f" ] && mv -f -- "$f" "$G/$$"' EXIT
exec 9>>"$L"
flock -x 9
mv -f -- "$f" "$G/$$"
"$@"
