#!/bin/bash
# putstart.sh: installs a side's START STATE. New in hill8: the eighth climb is not a restart; each side starts from
# its best earlier state, installed BEFORE its start row is taken (docs/START8.md, section 0). Run by whoever prepares
# the experiment, on a task that is set up (setup.sh task TASK) and whose side has no row yet; it refuses a task that
# has started and a side whose log.jsonl has a row (set rows aside first: tools/retire_startrows.py).
#
#   putstart.sh TASK SIDE --state ROOT [SHA] [--with-source]
#       a RECORDED STATE of an earlier climb. ROOT is that climb's directory (<the experiment>), SHA a snapshot
#       in ROOT/TASK/SIDE/tree (default: the snapshot of the side's LAST official row that counts; it prints which
#       row: its minute, its throughput, and whether it is also the side's best). From the snapshot it takes the
#       configuration (hill_config.py) and the `reusable/` package and puts them into TASK/SIDE/config.py (and
#       start_config.py: the same file) and TASK/SIDE/tree/reusable/, every path in them that names ROOT or another
#       /home/dev/local/hillN rewritten to this experiment's (it prints the lines).
#       It LISTS, and does not install, what else the snapshot changed against that climb's first commit (the
#       compiler's source under torch/; for vm engine/, rust/, test/; libraries built from them): the rule is "its
#       config.py and its reusable/ modules; its prior/ keeps the rest". A state whose configuration needs those
#       source changes WILL NOT RUN, or will not be that state, without them: the warning is printed whenever the
#       list is not empty. --with-source: the diff of the Python under torch/ is tried on this tree (git apply
#       --check) and applied only if all of it applies; else nothing is installed and it says which file. What
#       was applied is kept as TASK/SIDE/start_source.patch (and is in the start row's snapshot: a later diff
#       against the tree's first commit does not show it).
#   putstart.sh TASK SIDE --config FILE [--reusable DIR] [--what "TEXT"]
#       a configuration the preparer wrote (torch.vm's: a few lines that build the callable from a preset of its
#       package's library; this script knows nothing of presets): FILE becomes config.py and start_config.py as it
#       is; tree/reusable/ is the empty package unless DIR is given (its files are copied). TEXT is how TASK.md
#       names the state (default: "a configuration installed by whoever prepared the experiment").
#   putstart.sh --remove TASK SIDE
#       the stock configuration (configs/TASK_SIDE_start.py) and the empty reusable/ again; applied source changes
#       are taken out (or nothing is touched, if they do not come out cleanly).
# Every form moves what was there (config.py, start_config.py, tree/reusable, start_state.txt, start_checks.json)
# to TASK/work/putstart_STAMP_SIDE_PID/before/: nothing is deleted. It writes TASK/SIDE/start_state.txt: first line
# "state: ..." (what tools/fill_start.py puts into TASK.md beside the start row and tools/startrows.sh into the
# row's note), then which form, from where, when, the checksums, the lines rewritten, what was not installed.
# NEXT: tools/checkstart.sh TASK SIDE (the announced checks; then the private probes), and only then
# tools/startrows.sh TASK, which refuses a side whose start state is not checked.
# HILL_PUTSTART_ROOT: a directory under work_setup/ that holds TASK/SIDE as setup.sh makes it (a trial: nothing of
# the experiment is touched; the paths are rewritten to that root).
H=<the experiment>
R=${HILL_PUTSTART_ROOT:-$H}
case "$R" in "$H"|"$H"/work_setup/?*) ;; *) echo "putstart: HILL_PUTSTART_ROOT names a directory under $H/work_setup/" >&2; exit 2;; esac
usage() {
  echo "putstart.sh TASK SIDE --state ROOT [SHA] [--with-source]   (ROOT: an earlier climb's directory, e.g. <the experiment>)" >&2
  echo "putstart.sh TASK SIDE --config FILE [--reusable DIR] [--what \"TEXT\"]" >&2
  echo "putstart.sh --remove TASK SIDE" >&2
  exit 2
}
REMOVE=""
[ "$1" = --remove ] && { REMOVE=1; shift; }
TASK=$1; SIDE=$2
[ $# -ge 2 ] || usage
shift 2
grep -q "\"$TASK\"" $H/tasks.json || { echo "putstart: $TASK is not a task of tasks.json" >&2; usage; }
case "$SIDE" in tc|vm) ;; *) echo "putstart: SIDE is tc or vm" >&2; usage;; esac
T=$R/$TASK; D=$T/$SIDE
[ -d $D/tree ] || { echo "putstart: $D/tree is not there: $TASK is not set up (setup.sh task $TASK)"; exit 1; }
[ -e $T/start_time ] && { echo "putstart: $TASK has started: not touched"; exit 1; }
[ -s $D/log.jsonl ] && { echo "putstart: $D/log.jsonl has a row: a start state is installed before any row (tools/retire_startrows.py sets rows aside)"; exit 1; }
STAMP=$(date -u +%m%d_%H%M%S)
W=$T/work/putstart_${STAMP}_${SIDE}_$$
NAME=torch.compile; [ $SIDE = vm ] && NAME=torch.vm

stock_reusable() { # stock_reusable DIR: the empty package, as setup.sh makes it
  mkdir -p $1
  cat > $1/__init__.py <<'PYEOF'
"""Reusable pieces of PyTorch this side wrote: modules and functions any model could use (see RULES.md,
"The model's code"). Imported as `reusable` (the tree is first on sys.path); snapshotted with the tree."""
PYEOF
}
unsource() { # the source changes of the start state that is installed come out of the tree again, or nothing is touched
  [ -s $D/start_source.patch ] || return 0
  (cd $D/tree && GIT_CEILING_DIRECTORIES=$D git apply -R --check $D/start_source.patch) || { echo "putstart: the source changes of the start state that is installed ($D/start_source.patch) do not come out of $D/tree cleanly: nothing touched"; exit 1; }
  (cd $D/tree && GIT_CEILING_DIRECTORIES=$D git apply -R $D/start_source.patch) || exit 1
  echo "the source changes of the start state that was installed are taken out of $D/tree"
}
aside() { # what is there goes to $W/before
  mkdir -p $W/before
  for f in config.py start_config.py start_state.txt start_checks.json start_source.patch; do
    [ -e $D/$f ] && mv $D/$f $W/before/
  done
  [ -e $D/tree/reusable ] && mv $D/tree/reusable $W/before/reusable
  return 0
}

if [ -n "$REMOVE" ]; then
  [ -s $H/configs/${TASK}_${SIDE}_start.py ] || { echo "putstart: $H/configs/${TASK}_${SIDE}_start.py is not there"; exit 1; }
  unsource
  aside
  cp $H/configs/${TASK}_${SIDE}_start.py $D/config.py
  cp $D/config.py $D/start_config.py
  stock_reusable $D/tree/reusable
  echo "$TASK $SIDE: the stock configuration and the empty reusable/ again (what was there: $W/before)"
  exit 0
fi

FORM=$1; shift
case "$FORM" in --state|--config) ;; *) usage;; esac
[ -s $D/start_source.patch ] && { echo "putstart: the start state that is installed applied source changes to the tree: take it out first (putstart.sh --remove $TASK $SIDE)"; exit 1; }
mkdir -p $W/new
SOURCE=""; LISTED=0
case "$FORM" in
--state)
  ROOT=${1%/}; shift
  SHA=""; WITH=""
  for a in "$@"; do case "$a" in --with-source) WITH=1;; -*) usage;; *) SHA=$a;; esac; done
  SRC=$ROOT/$TASK/$SIDE
  [ -n "$ROOT" ] && [ -s $SRC/log.jsonl ] && [ -d $SRC/tree/.git ] || { echo "putstart: $SRC has no log.jsonl or no tree with snapshots (ROOT is an earlier climb's directory)"; exit 1; }
  [ "$(cd $ROOT && pwd -P)" = "$(cd $H && pwd -P)" ] && { echo "putstart: ROOT is this experiment"; exit 1; }
  GIT="git --no-optional-locks -C $SRC/tree"
  # Which row: the last official row that counts (or the one of SHA); printed, and kept for start_state.txt.
  python3 -I - "$SRC/log.jsonl" "$ROOT/$TASK/start_time" "$SHA" "$ROOT" > $W/new/row.txt <<'PY' || { cat $W/new/row.txt; exit 1; }
import json, os, sys, time
log, start_file, sha, root = sys.argv[1:5]
rows = [r for r in (json.loads(l) for l in open(log) if l.strip()) if r.get("kind") == "official" and r.get("sha")]
start = float(open(start_file).read()) if os.path.exists(start_file) else None
unit = next((r.get("unit") for r in rows if r.get("unit")), "")
climb = {"hill": "first", "hill2": "second", "hill3": "third", "hill4": "fourth", "hill5": "fifth", "hill6": "sixth", "hill7": "seventh"}.get(os.path.basename(root), os.path.basename(root))


def when(r):
    t = r.get("handed_time") or r.get("time")
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)) if t else r.get("utc", "")[:16].replace("T", " ")


def speed(r):
    return f"{r.get('qps') or 0:,.0f} / {r.get('qps_unsynced') or 0:,.0f} {unit}"


def show(r):
    t = r.get("handed_time") or r.get("time")
    minute = f"minute {(t - start) / 60:.0f} of that climb, handed in " if start and t and t > start else ("before that climb's start, " if start and t else "")
    return f"{minute}{when(r)} UTC, {speed(r)}" + ("" if r.get("eligible") else ", DOES NOT COUNT")


counting = [r for r in rows if r.get("eligible")]
best = max(counting, key=lambda r: r["qps"], default=None)
if sha:
    mine = [r for r in rows if r["sha"].startswith(sha)]
    row = mine[-1] if mine else None
    full = row["sha"] if row else sha
    which = "the recorded state" if row else "the snapshot (no official row has it)"
else:
    if not counting:
        print(f"putstart: {log} has no official row that counts ({len(rows)} official rows): name a snapshot (SHA)")
        sys.exit(1)
    row = counting[-1]
    full = row["sha"]
    which = "its final state" if row is rows[-1] else "its last recorded state that counts"
print(full)
print(f"{which} of the {climb} climb on this task"
      + (f" (its row of {when(row)} UTC there: {speed(row)}" + ("" if row.get("eligible") else "; that row did not count") + ")" if row else "") + f", snapshot {full[:10]}")
print(f"{len(rows)} official rows, {len(counting)} count; the last: {show(rows[-1]) if rows else 'none'} [{(rows[-1].get('note') or '')[:60] if rows else ''}]")
print("the row taken: " + (show(row) + f" [{(row.get('note') or '')[:60]}]" if row else "none (a snapshot by its name)"))
if best is not None:
    print("the side's best row that counts: " + show(best) + (" (the same row)" if best is row else f" (ANOTHER row: snapshot {best['sha'][:10]})"))
PY
  SHA=$(sed -n 1p $W/new/row.txt)
  STATE=$(sed -n 2p $W/new/row.txt)
  sed -n '3,$p' $W/new/row.txt
  $GIT cat-file -e "$SHA^{commit}" 2> /dev/null || { echo "putstart: $SRC/tree has no snapshot $SHA"; exit 1; }
  SHA=$($GIT rev-parse "$SHA^{commit}")
  $GIT show "$SHA:hill_config.py" > $W/new/config.py || { echo "putstart: snapshot $SHA has no hill_config.py"; exit 1; }
  if $GIT cat-file -e "$SHA:reusable" 2> /dev/null; then
    $GIT archive "$SHA" reusable | tar -x -C $W/new || exit 1
  else
    stock_reusable $W/new/reusable
  fi
  FIRST=$($GIT rev-list --max-parents=0 "$SHA" | tail -1)
  # What else the snapshot changed against that climb's first commit: listed, not installed.
  $GIT diff --name-status "$FIRST" "$SHA" -- . ':(exclude)hill_config.py' ':(exclude)reusable' > $W/new/not_installed.txt
  LISTED=$(wc -l < $W/new/not_installed.txt)
  FROM="--state $ROOT $SHA (first commit of that climb's tree: ${FIRST:0:10})"
  if [ -n "$WITH" ]; then
    $GIT diff "$FIRST" "$SHA" -- torch ':(exclude)*.so' ':(exclude)*.lock' ':(exclude)*.pyc' > $W/new/source.patch
    if [ -s $W/new/source.patch ]; then
      if ! (cd $D/tree && GIT_CEILING_DIRECTORIES=$D git apply --check $W/new/source.patch) 2> $W/new/apply.err; then
        echo "putstart: REFUSED: --with-source: the snapshot's changes under torch/ do not apply to $D/tree (nothing installed):"
        head -12 $W/new/apply.err | sed 's/^/  /'
        exit 1
      fi
      SOURCE=$W/new/source.patch
    else
      echo "--with-source: the snapshot changed nothing under torch/ (binaries aside)"
    fi
  fi
  ;;
--config)
  FILE=$1; shift
  DIR=""; STATE="a configuration installed by whoever prepared the experiment"
  while [ $# -gt 0 ]; do
    case "$1" in --reusable) DIR=${2%/}; shift 2;; --what) STATE=$2; shift 2;; *) usage;; esac
  done
  [ -s "$FILE" ] || { echo "putstart: $FILE is not there"; exit 1; }
  cp "$FILE" $W/new/config.py
  if [ -n "$DIR" ]; then
    [ -d "$DIR" ] || { echo "putstart: $DIR is not a directory"; exit 1; }
    mkdir -p $W/new/reusable
    (cd "$DIR" && tar -c --exclude=__pycache__ --exclude='*.pyc' .) | tar -x -C $W/new/reusable || exit 1
    [ -e $W/new/reusable/__init__.py ] || stock_reusable $W/new/reusable
  else
    stock_reusable $W/new/reusable
  fi
  ROOT=""
  FROM="--config $(cd "$(dirname "$FILE")" && pwd)/$(basename "$FILE")${DIR:+ --reusable $DIR} ($(sha256sum < "$FILE" | cut -c1-16)...)"
  ;;
*) usage;;
esac

# Paths: a recorded state names its own climb's directory (its tree, kernels beside its modules). Every such path
# becomes this experiment's; the lines are printed. The --config form is installed as it is.
: > $W/new/rewritten.txt
if [ "$FORM" = --state ]; then
  python3 -I - "$W/new" "$ROOT" "$R" "$TASK/$SIDE" > $W/new/rewritten.txt <<'PY'
import os, re, sys
new, root, dest, mine = sys.argv[1:5]
pattern = re.compile(r"(?:" + re.escape(root) + r"|/home/dev/local/hill\d*)(?![\w.-])")
files = [os.path.join(new, "config.py")] + sorted(os.path.join(d, f) for d, _, fs in os.walk(os.path.join(new, "reusable")) for f in fs)
for path in files:
    name = os.path.relpath(path, new)
    try:
        lines = open(path, encoding="utf-8").read().split("\n")
    except UnicodeDecodeError:
        if pattern.search(open(path, "rb").read().decode("latin-1")):
            print(f"{name}: NOT TEXT and it names a path of an earlier climb: not rewritten")
        continue
    changed = False
    for i, line in enumerate(lines):
        after = pattern.sub(dest, line)
        if after != line:
            changed = True
            outside = [p for p in re.findall(re.escape(dest) + r"[\w./-]*", after) if not p.startswith(f"{dest}/{mine}/tree")]
            print(f"{name}:{i + 1}: {line.strip()[:150]}" + (f"   <- NOT IN THE SIDE'S TREE after rewriting ({outside[0][len(dest):]}): a state that reads it is not all in its snapshot" if outside else ""))
            lines[i] = after
    if changed:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
PY
fi

# The swap: what is there goes aside, the staged files come in.
aside
mv $W/new/config.py $D/config.py
cp $D/config.py $D/start_config.py
mv $W/new/reusable $D/tree/reusable
if [ -n "$SOURCE" ]; then
  (cd $D/tree && GIT_CEILING_DIRECTORIES=$D git apply $SOURCE) || { echo "putstart: the source changes passed the check and did not apply: look at $D/tree (config.py and reusable/ are installed; $W/before has what was there)"; exit 1; }
  cp $SOURCE $D/start_source.patch
fi
N=$(find $D/tree/reusable -type f -not -path "*/__pycache__/*" | wc -l)
SUM=$(bash $H/tools/statesum.sh $D)
{ echo "state: $STATE"
  echo "side: $TASK $SIDE ($NAME); installed $(date -u +%FT%TZ) by tools/putstart.sh $FROM"
  echo "statesum: $SUM"
  echo "config.py (= start_config.py): $(sha256sum < $D/config.py | cut -d' ' -f1)"
  echo "tree/reusable/: $N file(s)"
  (cd $D/tree && find reusable -type f -not -path "*/__pycache__/*" | LC_ALL=C sort | xargs -r sha256sum | sed 's/^/  /')
  echo "lines rewritten (a path of the earlier climb -> this experiment's): $(wc -l < $W/new/rewritten.txt)"
  sed 's/^/  /' $W/new/rewritten.txt
  if [ "$FORM" = --state ]; then
    echo "NOT INSTALLED: what else the snapshot changed against that climb's first commit: $LISTED file(s)$([ -n "$SOURCE" ] && echo "; of them the Python under torch/ WAS APPLIED (--with-source: start_source.patch, $(grep -c '^diff --git' $SOURCE) files)")"
    sed 's/^/  /' $W/new/not_installed.txt
  fi
} > $D/start_state.txt

echo "$TASK $SIDE: start state installed: $STATE"
echo "  config.py and start_config.py ($(wc -l < $D/config.py) lines), tree/reusable/: $N file(s): $(cd $D/tree/reusable && find . -type f -not -path "*/__pycache__/*" | LC_ALL=C sort | sed 's#^\./##' | tr '\n' ' ')"
echo "  lines rewritten: $(wc -l < $W/new/rewritten.txt)"
sed 's/^/    /' $W/new/rewritten.txt
if [ "$FORM" = --state ]; then
  echo "  NOT INSTALLED (the snapshot's other changes against that climb's first commit): $LISTED file(s)$([ -n "$SOURCE" ] && echo ", the Python under torch/ applied")"
  for top in torch engine rust test; do
    n=$(grep -c -P "^\S+\t(\S+\t)?$top/" $W/new/not_installed.txt)
    [ "$n" -gt 0 ] && { echo "    $top/: $n"; grep -P "^\S+\t(\S+\t)?$top/" $W/new/not_installed.txt | head -40 | sed 's/^/      /'; [ "$n" -gt 40 ] && echo "      ... ($n in all: $D/start_state.txt)"; }
  done
  n=$(grep -c -v -P "^\S+\t(\S+\t)?(torch|engine|rust|test)/" $W/new/not_installed.txt)
  [ "$n" -gt 0 ] && { echo "    elsewhere: $n"; grep -v -P "^\S+\t(\S+\t)?(torch|engine|rust|test)/" $W/new/not_installed.txt | head -20 | sed 's/^/      /'; }
  if [ "$LISTED" -gt 0 ] && [ -z "$SOURCE" ]; then
    echo "  WARNING: this state changed its compiler's source, and those changes are NOT in $D/tree. A configuration that"
    echo "  needs them will not run, or will not be that state, without them (its start row and its checks will say).  With"
    echo "  --with-source the Python under torch/ is applied if it applies; engine/, rust/, test/ and libraries never are."
  fi
fi
echo "  what was there: $W/before; the record: $D/start_state.txt"
echo "next: $H/tools/checkstart.sh $TASK $SIDE (the announced checks; then the private probes: checkstart.sh $TASK $SIDE --private yes|no), then $H/tools/startrows.sh $TASK"
