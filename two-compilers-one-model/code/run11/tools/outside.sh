#!/bin/bash
# outside.sh LIMIT [--owner NAME] -- COMMAND...: a GPU job of the machine's OTHER work (not of the experiment), run
# through the experiment's queue so that it has a place in the one order and a limit, and cannot stall a timing.
# For a COMMAND that takes the machine's lock ITSELF, shared, through /home/dev/local/cfgloop/r28/gpu_shared.sh
# (cfgloop/v4/scratch_sw2/gpy.sh and what calls it): it is handed in as an UNTIMED job with --own-lock, which runs
# it under the queue's holder but NOT under a second hold of the machine's lock (tools/gpuq.py says why a second one
# can stall: the inner gpu_shared.sh waits while a timed job has its file in gpu_want/, and that timed job waits for
# the outer lock; with --own-lock the timed job goes first and COMMAND's own gpu_shared.sh takes the lock behind it).
#   LIMIT     seconds from the job's start (its wait for its own lock included). At the limit EVERYTHING of the job
#             is killed (SIGTERM, 5 s, SIGKILL; what left its session too), the command exits 124, and a script that
#             writes a done-file behind its test (gcls.sh) has not written it: hand it in again with a longer limit.
#             While it runs, every timed job of the experiment behind it waits for it (for at most LIMIT): give the
#             shortest limit that fits; never while a pair climbs unless the wait is meant.
#   --owner   the place it takes (default outside/main: ONE job at a time; a second is refused with status 75).
#             Jobs with different owners run side by side with each other and with the experiment's untimed jobs.
# Its line goes to queue/log.jsonl like every ticket's; its own output is the command's.
H=/home/dev/local/hill11
LIMIT=$1; shift
OWNER=outside/main
[ "$1" = --owner ] && { OWNER=outside/$2; shift 2; }
[ "$1" = -- ] && shift
case "$LIMIT" in ''|*[!0-9]*) echo "outside.sh LIMIT [--owner NAME] -- COMMAND...  (LIMIT: whole seconds)" >&2; exit 2;; esac
[ $# -ge 1 ] || { echo "outside.sh LIMIT [--owner NAME] -- COMMAND..." >&2; exit 2; }
exec python3 -I $H/tools/gpuq.py run --owner "$OWNER" --kind untimed --limit $LIMIT --own-lock --what "outside: $*" -- "$@"
