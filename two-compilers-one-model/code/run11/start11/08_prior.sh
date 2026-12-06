#!/bin/bash
# 08_prior.sh: TASK/SIDE/prior/ for the four sides of the eleventh climb (RULES.md, "What you may change", says what
# each is for). Read-only sources: the tenth's prior directories (/home/dev/local/hill10/llm/SIDE/prior: what was
# published of a side's work in the climbs four to nine, and for tc the record of its restoration), the published
# files of the tenth climb (/home/dev/local/explanations/two-compilers-one-model/results/run10: each side's own
# directory and its own reading), and the tenth's verdicts (hill10/llm/acc/out/verdicts.json: a side's own rows).
#   llm/SIDE/prior      to READ AND REUSE: the tenth's prior/ as it was; published/run10/llm/ = EVERYTHING the side
#                       published of the tenth (tc: the modules of its final state's reusable/; vm: its changes to
#                       the compiler as a patch); tenth/reading.txt (the reading of ITS best state), tenth/checks.txt.
#   seq2seq/SIDE/prior  to READ, AS TEXT: published/run4..run10/TASK/{config.py,start_config.py,journal.md,log.jsonl}
#                       of its own side and NOTHING ELSE: no reusable/, no patch, no restoration/ (the brief: neither
#                       side copies from the other task's directories of this or earlier experiments).
# A side gets only its own side's files. A task that has started is not touched. README.md of each is written here.
set -e
H=/home/dev/local/hill11
T10=/home/dev/local/hill10/llm
PUB=/home/dev/local/explanations/two-compilers-one-model/results/run10
for T in llm seq2seq; do [ -e $H/$T/start_time ] && { echo "08_prior: $T has started: nothing touched"; exit 1; }; done
checks() { # checks SIDE: what the tenth's checks said of each recorded state of SIDE
  python3 -I - $T10/acc/out/verdicts.json $1 <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
print("What the checks after the tenth climb's deadline said of each of your recorded states (row, tokens/s with a")
print("synchronization after every call, verdict, why). `pending`: a check that did not run to its end.")
for row in v["rows"][sys.argv[2]]:
    print(f"{row['name']}  {row['qps'] or 0:7.0f}  {row['state']:8s} {row.get('why') or ''}")
PY
}
for SIDE in tc vm; do
  NAME=torch_compile; [ $SIDE = vm ] && NAME=torch_vm
  # ---- llm
  P=$H/llm/$SIDE/prior
  [ -e $P ] && { echo "08_prior: $P is there: not made again (move it away first)"; exit 1; }
  mkdir -p $P.new
  cp -a $T10/$SIDE/prior/. $P.new/
  mv $P.new/README.md $P.new/README_climbs_4_to_9.md
  mkdir -p $P.new/published/run10 $P.new/tenth
  cp -a $PUB/llm/$SIDE $P.new/published/run10/llm
  cp $PUB/readings/${NAME}_best_state.txt $P.new/tenth/reading.txt
  checks $SIDE > $P.new/tenth/checks.txt
  find $P.new -name __pycache__ -prune -exec rm -rf {} + 2> /dev/null || true
  mv $P.new $P
  # ---- seq2seq
  Q=$H/seq2seq/$SIDE/prior
  [ -e $Q ] && { echo "08_prior: $Q is there: not made again (move it away first)"; exit 1; }
  mkdir -p $Q.new/published
  for RUN in $T10/$SIDE/prior/published/run*; do
    for TASKDIR in $RUN/*/; do
      D=$Q.new/published/$(basename $RUN)/$(basename $TASKDIR); mkdir -p $D
      for f in config.py start_config.py journal.md log.jsonl; do [ -f $TASKDIR/$f ] && cp $TASKDIR/$f $D/; done
    done
  done
  mkdir -p $Q.new/published/run10/llm
  for f in config.py start_config.py journal.md log.jsonl; do cp $PUB/llm/$SIDE/$f $Q.new/published/run10/llm/; done
  mv $Q.new $Q
done
echo "08_prior: made"; for T in llm seq2seq; do for SIDE in tc vm; do echo "  $T/$SIDE/prior: $(find $H/$T/$SIDE/prior -type f | wc -l) files, $(du -sh $H/$T/$SIDE/prior | cut -f1)"; done; done
