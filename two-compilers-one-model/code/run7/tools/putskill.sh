#!/bin/bash
# putskill.sh [--allow NAME,NAME...] [TASK...]: copies THE SKILL (the text that tells an agent how to optimize with its
# compiler: each side's first thing to read) into every side's directory of the tasks given (default: every task of
# tasks.json that has been set up). Run by whoever prepares the experiment when the texts are final, BEFORE
# tools/mkprompts.py and start.sh; a task that has started is not touched. New in hill7 (the seventh climb's design).
#   torch.vm      $HILL_SKILL_VM (default /home/dev/local/cfgloop/v4/skill2/pkg): SKILL.md -> TASK/vm/SKILL.md,
#                 reference/*.md -> TASK/vm/reference/, examples/*.py and *.txt -> TASK/vm/examples/
#   torch.compile $HILL_SKILL_TC (default /home/dev/local/cfgloop/v4/skill2/tc): SKILL.md -> TASK/tc/SKILL.md
# The torch.vm text is written for an INSTALLED package (`python -m torch.vm PAGE`, `python -m torch.vm.examples.NAME
# MODE`); the climb's engine has neither, so a note of six lines is put right below the title of the COPY (the body
# is not changed): the pages are the files beside it, and an example is run with the side's `run` on its copy.
# It REFUSES, and copies nothing, when
#   - a source is missing (either SKILL.md, a reference page the text names, the examples' directory), or
#   - the torch.vm text cites an example that has no file (tools/skill_cites.py says how a citation is recognized;
#     it lists them; `--allow NAME,NAME` passes names that are not examples: the rule is syntactic).
# An example the packaged directory does not hold yet is taken, by its name, from the two directories the examples
# were written in (skill2/work/probes, skill2/examples), and the output says so.
# Each side's directory also gets skill_source.txt: where its text came from, when, and the files' checksums.
set -e
H=<the experiment>
VM=${HILL_SKILL_VM:-/home/dev/local/cfgloop/v4/skill2/pkg}
TC=${HILL_SKILL_TC:-/home/dev/local/cfgloop/v4/skill2/tc}
OLD="$(dirname $VM)/work/probes $(dirname $VM)/examples"
ALLOW=""
[ "$1" = --allow ] && { ALLOW=",$2,"; shift 2; }
TASKS="$*"
[ -n "$TASKS" ] || TASKS=$(python3 -I -c "import json; print(' '.join(json.load(open('$H/tasks.json'))))")

# ---- the sources
bad=0
[ -s $VM/SKILL.md ] || { echo "putskill: MISSING $VM/SKILL.md (the torch.vm text)"; bad=1; }
[ -s $TC/SKILL.md ] || { echo "putskill: MISSING $TC/SKILL.md (the torch.compile text)"; bad=1; }
ls $VM/examples/*.py > /dev/null 2>&1 || { echo "putskill: MISSING $VM/examples/*.py (the examples of the torch.vm text)"; bad=1; }
[ $bad = 0 ] || { echo "putskill: nothing copied"; exit 1; }
PAGES=$(grep -o 'python -m torch\.vm [a-z| ]*' $VM/SKILL.md | sed 's/python -m torch\.vm //' | tr '|' ' ' | tr -s ' ' '\n' | sort -u | tr '\n' ' ')
for p in $PAGES; do
  [ -s $VM/reference/$p.md ] || { echo "putskill: MISSING $VM/reference/$p.md (the text names the page \`python -m torch.vm $p\`)"; bad=1; }
done
[ $bad = 0 ] || { echo "putskill: nothing copied"; exit 1; }

# ---- the examples the text cites, against the files there are
S=$(mktemp -d /tmp/putskill.XXXXXX)
mkdir -p $S/examples
cp $VM/examples/*.py $S/examples/
for f in $VM/examples/*.txt; do [ -f "$f" ] && cp "$f" $S/examples/; done   # OUTPUT.txt: the record `check_claims` compares with
python3 -I $H/tools/skill_cites.py $VM/SKILL.md $VM/reference/*.md > $S/cites.txt
MODES=" $(cut -f2 $S/cites.txt | tr '\n' ' ') "   # a name that is a MODE of a cited example is that example's, not one of its own
missing=""; taken=""
while IFS=$'\t' read -r name modes files; do
  [ -f $S/examples/$name.py ] && continue
  case "$MODES" in *" $name "*) continue;; esac
  case "$ALLOW" in *",$name,"*) continue;; esac
  found=""
  for d in $OLD; do [ -z "$found" ] && [ -f $d/$name.py ] && found=$d/$name.py; done
  if [ -n "$found" ]; then cp $found $S/examples/$name.py; taken="$taken $name"; else missing="$missing $name:$files"; fi
done < $S/cites.txt
[ -n "$taken" ] && echo "putskill: not in $VM/examples yet, taken by name from the directories they were written in:$taken"
if [ -n "$missing" ]; then
  echo "putskill: REFUSED: the torch.vm text cites examples that have no file in $VM/examples:"
  for m in $missing; do echo "  ${m%%:*}   (cited in ${m#*:})"; done
  echo "putskill: nothing copied. Names that are not examples (the rule is syntactic: tools/skill_cites.py): --allow NAME,NAME"
  exit 1
fi
grep -q 'torch\.vm\.examples\|python -m ' $TC/SKILL.md && echo "putskill: NOTE: the torch.compile text names a module to run (grep 'python -m' $TC/SKILL.md): it gets no note; read it"

# ---- the copies
for TASK in $TASKS; do
  T=$H/$TASK
  [ -d $T/vm ] && [ -d $T/tc ] || { echo "putskill: $TASK is not set up (setup.sh task $TASK): skipped"; continue; }
  [ -e $T/start_time ] && { echo "putskill: $TASK has started: not touched"; continue; }
  mkdir -p $T/vm/reference $T/vm/examples
  python3 -I - $VM/SKILL.md $T/vm/SKILL.md.new "$TASK" <<'PY'
import sys
src, dest, task = sys.argv[1:4]
lines = open(src).read().split("\n")
title = next(i for i, line in enumerate(lines) if line.startswith("# "))   # the title: the first heading (below the front matter)
note = [
    "",
    f"> **In this experiment (task `{task}`) this text is handed to you as files, not as an installed package.**",
    "> A reference page, `python -m torch.vm PAGE`, is the file `reference/PAGE.md` beside this file (`api`, `regions`,",
    f"> `rewrites`, `library`). An example, \"(`NAME MODE`)\" or `python -m torch.vm.examples.NAME MODE`, is run on its",
    f"> copy in `examples/` beside this file, on the CPU, with your side's `run`:",
    f"> `(cd <the experiment>/{task}/vm && <the experiment>/run {task} vm python -m examples.NAME MODE)`",
    "> (from that directory, as a module: the examples import each other). They are examples: none is the task.",
]
open(dest, "w").write("\n".join(lines[:title + 1] + note + lines[title + 1:]))
PY
  mv $T/vm/SKILL.md.new $T/vm/SKILL.md
  for f in $VM/reference/*.md; do cp $f $T/vm/reference/$(basename $f).new && mv $T/vm/reference/$(basename $f).new $T/vm/reference/$(basename $f); done
  for f in $S/examples/*.py $S/examples/*.txt; do [ -f "$f" ] || continue; cp $f $T/vm/examples/$(basename $f).new && mv $T/vm/examples/$(basename $f).new $T/vm/examples/$(basename $f); done
  cp $TC/SKILL.md $T/tc/SKILL.md.new && mv $T/tc/SKILL.md.new $T/tc/SKILL.md
  { echo "copied $(date -u +%FT%TZ) by tools/putskill.sh from $VM (SKILL.md, reference/, examples/); a note of six lines was put below the title of SKILL.md"
    (cd $VM && sha256sum SKILL.md reference/*.md); (cd $S && sha256sum examples/*.py); } > $T/vm/skill_source.txt
  { echo "copied $(date -u +%FT%TZ) by tools/putskill.sh from $TC (SKILL.md, unchanged)"; (cd $TC && sha256sum SKILL.md); } > $T/tc/skill_source.txt
  echo "$TASK: vm/SKILL.md ($(wc -l < $T/vm/SKILL.md) lines, with the note), vm/reference/ ($(ls $T/vm/reference | wc -l) pages), vm/examples/ ($(ls $T/vm/examples/*.py | wc -l) files); tc/SKILL.md ($(wc -l < $T/tc/SKILL.md) lines)"
done
echo "putskill: done; next: python3 -I $H/tools/mkprompts.py"
