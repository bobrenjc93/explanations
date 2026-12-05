#!/bin/bash
# tc_side.sh [--go]: side tc of task llm for the TENTH climb's start (docs/START10.md, step "side tc"). TO BE RUN
# ONLY AFTER THE COORDINATOR'S WORD that the rewrite of side tc's final state (llm/tc) is done. Without --go it
# prints what it would do and touches nothing. It refuses a task that has started and a side it has already done.
#   0. it verifies that config.py and every module of tree/reusable/ are the rewrite's own copy of its final
#      state (work/final_native/) and, where the tree has its repository, the snapshot of its last commit with
#      nothing changed since: else REFUSED, nothing touched.
#   1. the rewrite's own journal, rows, summary, GPU log and outputs -> llm/tc/prior/restoration/ (journal.md,
#      log.jsonl, SUMMARY.txt, gpu.log, out/), so that the climb's journal.md and log.jsonl start empty and the
#      side can still read them (SUMMARY.txt is its map of tree/reusable/); a section on restoration/ is APPENDED
#      to llm/tc/prior/README.md (the coordinator's file: extended, not replaced). The rewrite's work/ stays.
#   2. the rewrite's recorded states and snapshot repository (states/, tree/.git, tree/hill_config.py)
#      -> work_setup/startrows_set_aside/restoration10/llm/ (the names tools/retire_startrows.py uses): the start
#      row is then the tree's FIRST commit, which is what the side's changes are read against.
#   3. the state itself is installed as the START STATE by tools/putstart.sh from a copy of what is there
#      (work_setup/start10/tc_state/: config.py, reusable/): config.py, start_config.py (the same file),
#      tree/reusable/ and start_state.txt. It checks that nothing changed by it (config.py and every module equal
#      to the copy) and REFUSES BEFORE step 1 when the rewrite changed the compiler's source (tree/torch against
#      the repository's first commit): such a state needs putstart's --source, by hand.
#   4. the staged README (work_setup/start10/staged/llm_tc_README.md) -> llm/tc/README.md.
#   5. the survey of the start state -> llm/tc/as_written.txt (work_setup/start10/survey.sh: one untimed job of
#      the queue, limit 600 s). HILL_TC_NO_SURVEY=1: not (a trial).
# NOT done here (the coordinator's): llm/tc/SKILL.md and PROF.md; tools/checkstart.sh llm tc and `--private none`.
# HILL_TC_SIDE_ROOT: a trial root under work_setup/ that holds llm/tc (nothing of the experiment is touched; the
# survey is not run there).
set -e
H=/home/dev/local/hill10
R=${HILL_TC_SIDE_ROOT:-$H}
case "$R" in "$H") ;; "$H"/work_setup/?*) export HILL_PUTSTART_ROOT=$R; HILL_TC_NO_SURVEY=1;; *) echo "tc_side: HILL_TC_SIDE_ROOT names a directory under $H/work_setup/" >&2; exit 2;; esac
T=$R/llm; D=$T/tc; S=$H/work_setup/start10
AS=$R/work_setup/startrows_set_aside/restoration10/llm; [ "$R" = "$H" ] || AS=$R/startrows_set_aside/restoration10/llm
KEEP=$S/tc_state; [ "$R" = "$H" ] || KEEP=$R/tc_state
WHAT="the ninth climb's final state as it was written again on this machine from its published configuration and journal (config.py and the modules of reusable/; the compiler's source unchanged)"
[ -d $D/tree/reusable ] && [ -s $D/config.py ] || { echo "tc_side: $D has no config.py or no tree/reusable"; exit 1; }
[ -e $T/start_time ] && { echo "tc_side: llm has started: nothing touched"; exit 1; }
[ -e $D/prior/restoration ] && { echo "tc_side: $D/prior/restoration is there: this was done (nothing touched)"; exit 1; }
[ -e $AS ] && { echo "tc_side: $AS is there: this was done, or half done (nothing touched)"; exit 1; }
[ -e $KEEP ] && { echo "tc_side: $KEEP is there: this was done, or half done (nothing touched)"; exit 1; }
[ -s $S/staged/llm_tc_README.md ] || { echo "tc_side: $S/staged/llm_tc_README.md is not there"; exit 1; }
N=$(grep -c '"kind": "official"' $D/log.jsonl 2> /dev/null || true); N=${N:-0}
CHANGED=0
if [ -d $D/tree/.git ]; then
  FIRST=$(git --no-optional-locks -C $D/tree rev-list --max-parents=0 HEAD | tail -1)
  CHANGED=$( { git --no-optional-locks -C $D/tree diff --name-only $FIRST HEAD -- torch; git --no-optional-locks -C $D/tree status --porcelain -- torch; } | wc -l)
fi
MODULES=$(cd $D/tree/reusable && ls *.py | tr '\n' ' ')
NATIVE=$D/work/final_native   # the rewrite's own copy of its final state
SAME=yes
if [ -d $NATIVE ]; then
  cmp -s $D/config.py $NATIVE/config.py || SAME="config.py is not work/final_native/config.py"
  for f in $MODULES; do cmp -s $D/tree/reusable/$f $NATIVE/$f || SAME="tree/reusable/$f is not work/final_native/$f"; done
  [ "$(cd $NATIVE && ls *.py | grep -v '^config.py$' | tr '\n' ' ')" = "$MODULES" ] || SAME="tree/reusable does not hold the modules of work/final_native"
else
  SAME="work/final_native is not there"
fi
if [ -d $D/tree/.git ]; then
  HEAD=$(git --no-optional-locks -C $D/tree rev-parse --short=10 HEAD)
  git --no-optional-locks -C $D/tree show HEAD:hill_config.py | cmp -s - $D/config.py || SAME="config.py is not the configuration of the tree's last snapshot ($HEAD)"
  [ -z "$(git --no-optional-locks -C $D/tree status --porcelain)" ] || SAME="the tree changed since its last snapshot ($HEAD)"
fi
echo "tc_side: $D: config.py $(wc -l < $D/config.py) lines, tree/reusable: $MODULES; official rows of the rewrite: $N; files of tree/torch changed against the first snapshot: $CHANGED; the state is the rewrite's final state (work/final_native${HEAD:+, snapshot $HEAD}): $SAME"
[ "$SAME" = yes ] || { echo "tc_side: REFUSED: $SAME: what is in $D is not verified to be the rewrite's final state; nothing touched"; exit 1; }
[ "$CHANGED" = 0 ] || { echo "tc_side: REFUSED: the rewrite changed the compiler's source (git -C $D/tree diff --stat $FIRST HEAD -- torch): its start state needs tools/putstart.sh --source PATCH, by hand; nothing touched"; exit 1; }
if [ "$1" != --go ]; then
  echo "tc_side: without --go nothing is touched. It would: move journal.md, log.jsonl, SUMMARY.txt, gpu.log, out/ to $D/prior/restoration/; set states/, tree/.git, tree/hill_config.py aside in $AS; install the state as the start state (tools/putstart.sh --config --reusable); put the staged README in; take the survey."
  exit 0
fi
# ---- 0. a copy of the state, before anything moves
mkdir -p $KEEP/reusable
cp -p $D/config.py $KEEP/config.py
(cd $D/tree/reusable && for f in *.py; do cp -p $f $KEEP/reusable/$f; done)
# ---- 1. the rewrite's journal, rows, summary, GPU log
mkdir -p $D/prior/restoration
for f in journal.md log.jsonl SUMMARY.txt gpu.log out; do [ -e $D/$f ] && mv $D/$f $D/prior/restoration/$f; done
cat >> $D/prior/README.md <<'EOF'

## `restoration/`: how your start state of the tenth climb was written again (added 5 December 2026)

Your code of the ninth climb was lost with the old machine. Before the tenth climb your ninth climb's final state
was written again on this machine, from your published configuration and journal: `config.py` and the modules of
`tree/reusable/` ARE that state, and it is where you start. `restoration/` holds the record of that work, to read.
START WITH `restoration/SUMMARY.txt`: it is the map of `tree/reusable/` (what each module does and assumes, what
was checked, where the state stands against your published rows of the old machine and why). Beside it:
`journal.md` (the order things happened in, every number), `log.jsonl` (its rows, this machine's), `gpu.log` (its
jobs), `out/` (the outputs its lines name as `out/...`). The scratch files its lines name as `work/...` are still
in your `work/`; the trees of its recorded states were set aside (your tree is the last of them). They are not rows
of this climb: your `journal.md` and `log.jsonl` start empty, and your start row is in TASK.md.
EOF
# ---- 2. the rewrite's states, outputs and snapshots: aside
mkdir -p $AS
[ -e $D/states ] && mv $D/states $AS/tc_states
[ -e $D/tree/.git ] && mv $D/tree/.git $AS/tc_tree_git
[ -e $D/tree/hill_config.py ] && mv $D/tree/hill_config.py $AS/tc_tree_hill_config.py
mkdir -p $D/out
# ---- 3. the start state
bash $H/tools/putstart.sh llm tc --config $KEEP/config.py --reusable $KEEP/reusable --what "$WHAT"
cmp $D/config.py $KEEP/config.py && cmp $D/config.py $D/start_config.py
for f in $KEEP/reusable/*.py; do cmp $f $D/tree/reusable/$(basename $f); done
[ "$(cd $D/tree/reusable && ls *.py | tr '\n' ' ')" = "$MODULES" ] || { echo "tc_side: tree/reusable does not hold the modules it held: look at $D/tree/reusable and $KEEP/reusable"; exit 1; }
echo "tc_side: the start state is installed and is byte for byte what was there (config.py = start_config.py; tree/reusable: $MODULES)"
# ---- 4. the README
cp -p $D/README.md $AS/tc_README_before.md
cp $S/staged/llm_tc_README.md $D/README.md.new && mv $D/README.md.new $D/README.md
# ---- 5. the survey
if [ -n "$HILL_TC_NO_SURVEY" ]; then
  echo "tc_side: the survey was NOT taken (a trial, or HILL_TC_NO_SURVEY): bash $S/survey.sh llm tc"
else
  bash $S/survey.sh llm tc || echo "tc_side: THE SURVEY FAILED: see above; again: bash $S/survey.sh llm tc"
fi
echo "tc_side: done. Still the coordinator's: $D/SKILL.md and PROF.md; then bash $H/tools/checkstart.sh llm tc (its speed check is a TIMED job) and bash $H/tools/checkstart.sh llm tc --private none"
