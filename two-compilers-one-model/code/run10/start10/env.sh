# env.sh: the environment of the tenth climb's preparation commands (source it). Not part of the harness.
# No CUDA variable is set here (the pod's GPU works since 4 December, 19:00 UTC). Bytecode and temporary files stay
# inside hill10. G: the prefix for anything the preparation runs itself: cores 76-79, under the guard, 32 GB.
export PATH=/usr/local/cuda-12.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPYCACHEPREFIX=/home/dev/local/hill10/work_setup/pycache
export TMPDIR=/home/dev/local/hill10/work_setup/start10/tmp
unset PYTHONPATH HILL_DRY HILL_DRY_ROOT HILL_CORES_JSON CUDA_VISIBLE_DEVICES CUDA_FABRIC_INIT_TIMEOUT_MS
G=/home/dev/local/hill10/work_setup/start10/g   # the prefix: g COMMAND...
