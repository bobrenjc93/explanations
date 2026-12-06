#!/bin/bash
# accjob.sh gpu|gpu_timed|gpu_lane TASK COMMAND...: a GPU job of the checks (TASK/acc/gpu, gpu_timed and gpu_lane
# are one line each that calls this): ONE JOB OF THE QUEUE (tools/gpuq.py), as every other GPU job of the experiment.
# New in hill7: hill6's three wrappers took TASK/gpu.lock (which no measurement held) and the machine's lock themselves.
#   gpu        an untimed job (shared with other untimed jobs), the timing cores, HILL_TIMEOUT seconds (default 1500)
#   gpu_timed  a timed job (alone on the GPU), the timing cores, HILL_TIMEOUT seconds (default 900)
#   gpu_lane   an untimed job on HILL_CORES (run_checks.py's lanes), HILL_TIMEOUT seconds (default 1500); HILL_BOOT
#              (optional) is a directory whose sitecustomize.py selects a tree
# The queue's owner is TASK/checks, TASK/checks-timed, TASK/checks-CORES (one place each; HILL_OWNER names another).
# HILL_TIMEOUT is the job's limit in the queue: while a task still climbs, the sides wait behind these jobs for as
# long, so run the checks of a finished task with a small --lanes and short limits, or after the last deadline.
MODE=$1; TASK=$2; shift 2
H=/home/dev/local/hill11
T=$H/$TASK
[ -d "$T/acc" ] && [ $# -ge 1 ] || { echo "accjob.sh gpu|gpu_timed|gpu_lane TASK COMMAND..." >&2; exit 2; }
TIMED=$(python3 -I $H/tools/cores.py timed)
export PATH=/home/dev/local/g/pytorch-env/bin:$HOME/.cargo/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=${HILL_CACHE:-$T/acc/cache}
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN   # a process group of one rank (task train): as `run` sets them
for v in $(env | grep -oE '^TORCH_[A-Z0-9_]*PROF[A-Z0-9_]*'); do unset $v; done   # the profile (tools/putprof.sh) is never part of a check
export HILL_NO_PROF=1
case "$MODE" in
  gpu)       KIND=untimed; OWNER=$TASK/checks; CORES=$TIMED; CAP=64; LIMIT=${HILL_TIMEOUT:-1500}; unset PYTHONPATH;;
  gpu_timed) KIND=timed; OWNER=$TASK/checks-timed; CORES=$TIMED; CAP=64; LIMIT=${HILL_TIMEOUT:-900}; unset PYTHONPATH;;
  gpu_lane)  KIND=untimed; CORES=${HILL_CORES:-$TIMED}; OWNER=$TASK/checks-$CORES; CAP=48; LIMIT=${HILL_TIMEOUT:-1500}
             if [ -n "$HILL_BOOT" ]; then export PYTHONPATH=$HILL_BOOT; else unset PYTHONPATH; fi;;
  *) echo "accjob.sh gpu|gpu_timed|gpu_lane TASK COMMAND..." >&2; exit 2;;
esac
unset CUDA_VISIBLE_DEVICES
exec python3 -I $H/tools/gpuq.py run --owner "${HILL_OWNER:-$OWNER}" --kind $KIND --limit $LIMIT --log $T/acc/gpu.log --what "$MODE: $*" -- \
  taskset -c $CORES python3 -I $H/tools/guard.py $CAP $((LIMIT + 60)) "$@"
