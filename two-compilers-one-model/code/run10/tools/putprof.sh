#!/bin/bash
# putprof.sh [--remove] [TASK...]: installs THE PROFILE into every side's directory of the tasks given (default:
# every task of tasks.json that has been set up): a tool both arms switch on with an environment variable on a
# command they start with `run` (torch.vm: TORCH_VM_PROF=PATH; torch.compile: TORCH_COMPILE_PROF=PATH); when the
# process ends it writes a report (line 2: `NEXT: ...`) and its data. Run by whoever prepares the experiment when
# the tool is proven, BEFORE tools/mkprompts.py and start.sh (a brief names the profile only where PROF.md is); a
# task that has started is not touched. `--remove` takes it out again (the hook's block; prof/ and PROF.md are moved
# to TASK/work/).
#   source   $HILL_PROF_SRC (default /home/dev/local/cfgloop/v4/prof1), READ ONLY: vmprof.py, vmprof_report.py,
#            hints.py, tcprof.py, README.md. Its site/sitecustomize.py is NOT used (below).
#   copies   TASK/vm/prof/: vmprof.py, vmprof_report.py, hints.py. TASK/tc/prof/: tcprof.py and, because it imports
#            them, vmprof.py and vmprof_report.py (hints.py is torch.vm's table: not copied; HILL_PROF_TC_HINTS=1
#            copies it too). TASK/SIDE/PROF.md: README.md with its first paragraph rewritten for how the hill
#            reaches the tool (the tc arm's with TORCH_COMPILE_PROF first). prof_source.txt: checksums.
# HOW THE HOOK IS REACHED. `run` puts ONE directory on PYTHONPATH: the side's boot directory, TASK/SIDE/boot, whose
# own sitecustomize.py selects the side's tree. Python imports one sitecustomize only, and the tool's own ends by
# running "the sitecustomize it hides", which chained from the boot's would be the boot's again: a loop. So the hill
# has A HOOK OF ITS OWN: this script appends a marked block to TASK/SIDE/boot/sitecustomize.py that, when
# TORCH_VM_PROF is set, puts TASK/SIDE/prof at the END of sys.path and imports vmprof, and when TORCH_COMPILE_PROF
# is set, tcprof; each in a try that writes one line to stderr; nothing else. With neither variable set (or with
# HILL_NO_PROF) it imports nothing.
# IT CANNOT REACH A MEASUREMENT: `measure`, `check` and the checks' wrappers (tools/accjob.sh) take every variable
# named TORCH_*PROF* out of the environment of what they start and set HILL_NO_PROF=1; an official row runs from a
# boot directory of its own (TASK/SIDE/states/STAMP.boot, written by measure.py), which has no such block, and the
# checks select a tree without any boot directory. A report is taken with `run`.
# It REFUSES, and copies nothing, when the source, a module or the README is missing, or the README's first
# paragraph is not the one this script knows how to rewrite.
set -e
H=/home/dev/local/hill10
SRC=${HILL_PROF_SRC:-/home/dev/local/cfgloop/v4/prof1}
REMOVE=""
[ "$1" = --remove ] && { REMOVE=1; shift; }
TASKS="$*"
[ -n "$TASKS" ] || TASKS=$(python3 -I -c "import json; print(' '.join(json.load(open('$H/tasks.json'))))")
block() { # block BOOT/sitecustomize.py [PROFDIR]: the marked block is taken out, and with PROFDIR written new
  python3 -I - "$@" <<'PY'
import os, sys
path, prof = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
text = open(path).read()
a, b = "# >>> the profile (tools/putprof.sh)\n", "# <<< the profile\n"
if a in text:
    text = text[:text.index(a)] + text[text.index(b) + len(b):]
if prof:
    text = text.rstrip("\n") + "\n" + a + f'''# The hill's own hook (Python imports one sitecustomize only: this file). Nothing is imported unless a variable of
# the tool is set; `measure` and `check` take the variables out and set HILL_NO_PROF: a report is taken with `run`.
import os as _os
if not _os.environ.get("HILL_NO_PROF") and (_os.environ.get("TORCH_VM_PROF") or _os.environ.get("TORCH_COMPILE_PROF")):
    sys.path.append({prof!r})  # at the end: the program's own modules come first
    if _os.environ.get("TORCH_VM_PROF"):
        try:
            import vmprof  # noqa: F401
        except Exception as _e:  # the profile never stops the program
            sys.stderr.write(f"sitecustomize: the profile of torch.vm was not turned on ({{type(_e).__name__}}: {{_e}})\\n")
    if _os.environ.get("TORCH_COMPILE_PROF"):
        try:
            import tcprof  # noqa: F401
        except Exception as _e:
            sys.stderr.write(f"sitecustomize: the profile of torch.compile was not turned on ({{type(_e).__name__}}: {{_e}})\\n")
''' + b
with open(path + ".new", "w") as f:
    f.write(text)
os.replace(path + ".new", path)
PY
}
if [ -n "$REMOVE" ]; then
  for TASK in $TASKS; do
    T=$H/$TASK
    [ -d $T/vm ] && [ -d $T/tc ] || continue
    [ -e $T/start_time ] && { echo "putprof: $TASK has started: not touched"; continue; }
    for arm in ${HILL_PROF_ARMS:-vm tc}; do   # hill8: HILL_PROF_ARMS=vm takes it out of the torch.vm side only (its profile ships in its package)
      D=$T/$arm; R=$T/work/prof_removed_$(date -u +%H%M%S)_$arm
      block $D/boot/sitecustomize.py
      mkdir -p $R
      for f in prof PROF.md prof_source.txt; do [ -e $D/$f ] && mv $D/$f $R/; done
    done
    echo "$TASK: the profile is taken out of: ${HILL_PROF_ARMS:-vm tc} (what was there: $T/work/prof_removed_*)"
  done
  exit 0
fi
bad=0
[ -d $SRC ] || { echo "putprof: MISSING $SRC (the profile's directory)"; echo "putprof: nothing copied"; exit 1; }
for f in vmprof.py vmprof_report.py hints.py tcprof.py README.md; do
  [ -s $SRC/$f ] || { echo "putprof: MISSING $SRC/$f"; bad=1; }
done
[ $bad = 0 ] || { echo "putprof: nothing copied"; exit 1; }
S=$(mktemp -d /tmp/putprof.XXXXXX)
# PROF.md of each arm: the README with its example line and its first paragraph ("**The switch is the variable.** ...")
# rewritten for the hill; everything behind that paragraph as it is.
python3 -I - $SRC/README.md $S <<'PY' || { echo "putprof: nothing copied"; exit 1; }
import sys
src, out = sys.argv[1:3]
text = open(src).read()
lines = text.split("\n")
try:
    code = next(i for i, l in enumerate(lines) if l.startswith("    TORCH_VM_PROF=") )
    first = next(i for i, l in enumerate(lines) if l.startswith("**The switch is the variable.**"))
    end = next(i for i in range(first, len(lines)) if not lines[i].strip())
except StopIteration:
    sys.exit(f"putprof: {src}: the example line (`    TORCH_VM_PROF=...`) or the first paragraph (`**The switch is the variable.**`) is not where this script knows it: its PROF.md cannot be written")
if not (code < first):
    sys.exit(f"putprof: {src}: the example line is not above the first paragraph")
for arm, var, other, wraps in (("vm", "TORCH_VM_PROF", "TORCH_COMPILE_PROF", "`torch.vm.vm`"), ("tc", "TORCH_COMPILE_PROF", "TORCH_VM_PROF", "`torch.compile`")):
    example = f"    /home/dev/local/hill10/run TASK {arm} env {var}=/home/dev/local/hill10/TASK/{arm}/work/prof.md python YOUR_PROGRAM.py"
    para = [f"**The switch is the variable `{var}`, set on a command you start with `run`** (the other arm's is `{other}`). In this",
            "experiment the tool is in `prof/` beside this file and nothing has to be put on any path: `run` starts every",
            "Python of your side through your side's boot directory, and its `sitecustomize.py` imports the profile in a process",
            f"that has the variable (it waits for `torch`, then wraps {wraps}). Nothing in the program changes; its shape",
            "follows no convention. `measure` and `check` take the variable out: a report is never part of a measurement, and",
            "a run under the profile is not a timing. When the process ends (it returns, `sys.exit`, an exception) the report",
            "is at the PATH you gave (`prof.md` below), its data beside it as `.json`; killed or ended by `os._exit`: none (use",
            "`_AFTER`); a GPU job that is stopped at its limit is killed: give it `_AFTER`, or a limit it fits."]
    new = lines[:code] + [example] + lines[code + 1:first] + para + lines[end:]
    with open(f"{out}/PROF_{arm}.md", "w") as f:
        f.write("\n".join(new))
PY
echo "putprof: from $SRC (vmprof.py, vmprof_report.py, hints.py, tcprof.py, README.md)"
for TASK in $TASKS; do
  T=$H/$TASK
  [ -d $T/vm ] && [ -d $T/tc ] || { echo "putprof: $TASK is not set up (setup.sh task $TASK): skipped"; continue; }
  [ -e $T/start_time ] && { echo "putprof: $TASK has started: not touched"; continue; }
  for arm in vm tc; do
    D=$T/$arm
    mkdir -p $D/prof.new
    cp $SRC/vmprof.py $SRC/vmprof_report.py $D/prof.new/
    [ $arm = vm ] && cp $SRC/hints.py $D/prof.new/
    [ $arm = tc ] && cp $SRC/tcprof.py $D/prof.new/
    [ $arm = tc ] && [ -n "$HILL_PROF_TC_HINTS" ] && cp $SRC/hints.py $D/prof.new/
    [ -e $D/prof ] && mv $D/prof $T/work/prof_before_$(date -u +%H%M%S)_$arm
    mv $D/prof.new $D/prof
    sed "s#TASK#$TASK#g" $S/PROF_$arm.md > $D/PROF.md.new && mv $D/PROF.md.new $D/PROF.md
    block $D/boot/sitecustomize.py $D/prof
    { echo "copied $(date -u +%FT%TZ) by tools/putprof.sh from $SRC; switched on by: $([ $arm = vm ] && echo TORCH_VM_PROF || echo TORCH_COMPILE_PROF)"; (cd $D/prof && find . -maxdepth 1 -type f | sort | xargs sha256sum); } > $D/prof_source.txt
  done
  echo "$TASK: vm/prof ($(ls $T/vm/prof | tr '\n' ' ')), tc/prof ($(ls $T/tc/prof | tr '\n' ' ')), PROF.md in both, the hill's hook in each side's boot/sitecustomize.py"
done
echo "putprof: done; next: python3 -I $H/tools/mkprompts.py (a brief names the profile where PROF.md is)"
