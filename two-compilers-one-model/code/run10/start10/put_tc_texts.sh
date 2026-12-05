#!/bin/bash
# put_tc_texts.sh: side tc's SKILL.md and PROF.md from their SOURCES, then both briefs. For the tenth climb the two
# texts of torch.compile are written again as sources in work_setup/skill_tc/ (SKILL.md, PROF.md; HILL_SKILL_TC names
# another directory); this installs them the way side vm's are installed:
#   SKILL.md  tools/putskill.sh, torch.compile's side alone (HILL_SKILL_ONLY=tc): llm/tc/SKILL.md, skill_source.txt
#   PROF.md   a copy, unchanged: llm/tc/PROF.md, and prof_source.txt (where from, when, the checksum). It then lists
#             every path under this experiment that PROF.md names and that is not there (a profile that needs files
#             or a hook beside the text is not installed by a copy of the text: tools/preflight10.sh says the same).
#   briefs    python3 -I tools/mkprompts.py llm (both sides: a brief names the profile where PROF.md is).
# Run it again whenever a source changes. It refuses a task that has started.
set -e
H=/home/dev/local/hill10
SRC=${HILL_SKILL_TC:-$H/work_setup/skill_tc}
D=$H/llm/tc
[ -e $H/llm/start_time ] && { echo "put_tc_texts: llm has started: nothing touched"; exit 1; }
bad=0
for f in SKILL.md PROF.md; do [ -s $SRC/$f ] || { echo "put_tc_texts: MISSING $SRC/$f"; bad=1; }; done
[ $bad = 0 ] || { echo "put_tc_texts: nothing installed"; exit 1; }
HILL_SKILL_ONLY=tc HILL_SKILL_TC=$SRC bash $H/tools/putskill.sh llm
cp $SRC/PROF.md $D/PROF.md.new && mv $D/PROF.md.new $D/PROF.md
{ echo "copied $(date -u +%FT%TZ) by work_setup/start10/put_tc_texts.sh from $SRC (PROF.md, unchanged)"; (cd $SRC && sha256sum PROF.md); } > $D/prof_source.txt
echo "llm: tc/PROF.md ($(wc -l < $D/PROF.md) lines)"
grep -o '`'"$H"'/[^` ]*' $D/PROF.md | tr -d '`' | sed 's/[.,:;)]*$//' | sort -u | while read p; do
  case "$p" in */work/prof.md|*/work/prof*|*YOUR_PROGRAM*|*/TASK/*|*/SIDE/*|*/TASK|*/SIDE) continue;; esac
  [ -e "$p" ] || echo "put_tc_texts: NAMED IN PROF.md AND NOT THERE: $p"
done
python3 -I $H/tools/mkprompts.py llm
echo "put_tc_texts: done; python3 -I $H/work_setup/start10/mk_texts_diff.py lists the briefs' paragraphs against the ninth climb's"
