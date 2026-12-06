# env.sh: the environment of the eleventh climb's preparation commands (source it from bash). Not part of the harness.
# Bytecode and temporary files stay inside hill11's work_setup.
export PATH=/usr/local/cuda-12.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PYTHONPYCACHEPREFIX=/home/dev/local/hill11/work_setup/pycache
export TMPDIR=/home/dev/local/hill11/work_setup/start11/tmp
mkdir -p $TMPDIR
unset PYTHONPATH HILL_DRY HILL_DRY_ROOT HILL_CORES_JSON CUDA_VISIBLE_DEVICES CUDA_FABRIC_INIT_TIMEOUT_MS HILL_PRIVATE HILL_START_ACCEPT HILL_START_SUBSET HILL_NO_AFTER
