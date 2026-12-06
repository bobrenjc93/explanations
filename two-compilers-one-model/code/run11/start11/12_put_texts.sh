#!/bin/bash
# 12_put_texts.sh [TASK...]: SKILL.md and PROF.md of both sides of the tasks (default: llm seq2seq), then the briefs.
# The tenth's work_setup/start10/put_tc_texts.sh did this for side tc of one task; here for the four sides:
#   the sources   python3 -I work_setup/start11/12_skill_sources.py (work_setup/skill_tc/TASK/, work_setup/skill_vm/TASK/)
#   vm SKILL.md   tools/putskill.sh, torch.vm's side alone, FROM THE SIDE'S OWN TREE (TASK/vm/tree/torch/vm: the two
#                 tasks' trees hold different engines and packages): SKILL.md, reference/, examples/, skill_source.txt
#   tc SKILL.md   tools/putskill.sh, torch.compile's side alone, from work_setup/skill_tc/TASK
#   PROF.md       a copy of its source, unchanged, with prof_source.txt (where from, when, the checksum); every path
#                 under this experiment that a PROF.md names and that is not there is listed
#   the briefs    python3 -I tools/mkprompts.py TASK...
# Run it again whenever a source or a vm tree's package changes ([C]: an engine or kernel change before the start).
# It refuses a task that has started. What a first profile of a start state said goes into the PROF.md of that side
# when work_setup/start11/prof_tried_TASK_SIDE.txt holds it (one sentence; see docs/START11.md).
set -e
H=/home/dev/local/hill11
# names the torch.vm text cites in backticks that are not examples (tools/putskill.sh's rule is syntactic): the tenth's list,
# and `ahead` (a key of a row of torch.vm.regions: reference/regions.md of llm/vm's tree, which the tenth's rows changed)
ALLOW=${HILL_SKILL_ALLOW:-__eq__,__getattr__,__hash__,asked,collapsed,compiled,constants,geqrf,in_pieces,own_graphs,ranges,remembered,said,tensor_split,whole_graphs,ahead}
TASKS=${*:-llm seq2seq}
for TASK in $TASKS; do [ -e $H/$TASK/start_time ] && { echo "12_put_texts: $TASK has started: nothing touched"; exit 1; }; done
python3 -I $H/work_setup/start11/12_skill_sources.py
for TASK in $TASKS; do
  HILL_SKILL_ONLY=vm HILL_SKILL_VM=$H/$TASK/vm/tree/torch/vm bash $H/tools/putskill.sh --allow $ALLOW $TASK
  HILL_SKILL_ONLY=tc HILL_SKILL_TC=$H/work_setup/skill_tc/$TASK bash $H/tools/putskill.sh $TASK
  for SIDE in tc vm; do
    SRC=$H/work_setup/skill_$SIDE/$TASK; D=$H/$TASK/$SIDE
    cp $SRC/PROF.md $D/PROF.md.new && mv $D/PROF.md.new $D/PROF.md
    { echo "copied $(date -u +%FT%TZ) by work_setup/start11/12_put_texts.sh from $SRC (PROF.md, unchanged)"; (cd $SRC && sha256sum PROF.md); } > $D/prof_source.txt
    echo "$TASK: $SIDE/PROF.md ($(wc -l < $D/PROF.md) lines)"
    grep -o '`'"$H"'/[^` ]*' $D/PROF.md | tr -d '`' | sed 's/[.,:;)]*$//' | sort -u | while read p; do
      case "$p" in */work/prof.md|*/work/prof*|*YOUR_PROGRAM*|*/TASK/*|*/SIDE/*|*/TASK|*/SIDE) continue;; esac
      [ -e "$p" ] || echo "12_put_texts: NAMED IN $TASK/$SIDE/PROF.md AND NOT THERE: $p"
    done
  done
done
python3 -I $H/tools/mkprompts.py $TASKS
