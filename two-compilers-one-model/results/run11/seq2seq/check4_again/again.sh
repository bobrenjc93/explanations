#!/bin/bash
# again.sh LABEL STATE K: one more run of seq2seq's check 4 (acc/after.py) on a recorded state, as the chain runs it
# (a timed job of the queue, the timing cores), with a fresh compile cache; the result goes to after_LABEL_runK.json here.
L=$1; S=$2; K=$3; D=/home/dev/local/cfgloop/r31/coord/after_again; H=/home/dev/local/hill11
mkdir -p $D/cache_${L}_$K
HILL_CACHE=$D/cache_${L}_$K HILL_OWNER=seq2seq/again $H/seq2seq/acc/gpu_timed python -I $H/seq2seq/acc/after.py --tree $S --config $S/hill_config.py --out $D/after_${L}_run$K.json --label $L > $D/after_${L}_run$K.log 2>&1
echo "$(date -u +%H:%M:%S) $L run $K rc=$?" >> $D/log.txt
