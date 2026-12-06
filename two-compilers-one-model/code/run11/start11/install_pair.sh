#!/bin/bash
# install_pair.sh [--dry] [--text FILE] [PATCH]: the coordinator's step [C] "a kernel pass in vm's start tree" of
# docs/START11.md: applies a patch of the form the pass's builder hands over (/home/dev/local/cfgloop/r29/pair/
# work/pair.patch: `diff -ruN` against the state hill10/llm/vm/states/1205_112826_b0f21acf1b, paths as in the
# state: torch/..., test/..., engine/..., rust/..., hill_config.py) to side vm's tree of task llm, rebuilds what
# must be rebuilt, and says what has to be run again. The tenth's work_setup/start10/install_ahead.sh did this for
# a list of files; a patch is applied here because that is what is handed over.
#   PATCH        default /home/dev/local/cfgloop/r29/pair/work/pair.patch
#   --dry        says what the patch touches and whether every hunk applies; changes nothing
#   --text FILE  what the pass is, IN ITS AUTHOR'S WORDS (the coordinator chooses it: the module's docstring, the
#                catalog entry, a paragraph of the builder's notes): goes into llm/vm/README.md between
#                `<!-- KERNEL PASS TEXT` and `<!-- END OF KERNEL PASS TEXT -->`. Without it the place stays empty
#                and the last lines say so.
# What it does, in order (it stops at the first thing that is not as expected, before anything is changed):
#   0. refuses a task that has started; finds how many leading path parts to strip (-p0, -p1 or -p2) so that the
#      patch's files are found in the tree; lists the files by kind.
#   1. THE TREE'S PART (torch/, test/, engine/, rust/): `patch --dry-run` first. A hunk that does not apply means
#      the tree is not the state the patch was made against (or the patch was applied already): REFUSED, nothing
#      changed. Then every file the patch touches is copied to work_setup/start11/pair_before/STAMP/ (nothing is
#      deleted), and the patch is applied.
#   2. THE CONFIGURATION'S PART (hill_config.py), if the patch has one. The state's hill_config.py is NOT this
#      climb's start configuration (the start configuration is the state's without the call the reading refused,
#      host.huge_code()): the part is applied to llm/vm/config.py ONLY when it applies there cleanly and the
#      result does not call host.huge_code(); then config.py and start_config.py are that file. Otherwise it is
#      NOT installed, the part is written to pair_before/STAMP/hill_config.part.patch, and the coordinator edits
#      config.py and start_config.py by hand (the two must stay the same file).
#   3. what must be rebuilt: the engine (llm/vm/build_rs.sh) when a file under engine/ changed, the crate of
#      passes (build_pass.sh) when one under rust/ changed; new files under engine/torch/_rust get their link in
#      tree/torch/_rust (sides_lib.sh, own_engine_links). Python alone: nothing is built.
#   4. the record: llm/vm/start_state.txt gets a paragraph "ALSO INSTALLED" (the patch's sha256, its files); the
#      README's marked place gets --text.
#   5. WHAT HAS TO BE RUN AGAIN, printed (and kept in pair_before/STAMP/AGAIN.txt): everything that was made from
#      the tree as it was.
# HILL_PAIR_SIDE: another directory in the place of llm/vm (a TRIAL on a copy under work_setup/: nothing of the
# experiment is touched; the builds are then skipped, and said to be).
set -e
H=/home/dev/local/hill11
V=${HILL_PAIR_SIDE:-$H/llm/vm}
case "$V" in "$H/llm/vm"|"$H"/work_setup/?*) ;; *) echo "install_pair: HILL_PAIR_SIDE names a directory under $H/work_setup/" >&2; exit 2;; esac
TRIAL=; [ "$V" = "$H/llm/vm" ] || TRIAL=1
DRY=; TEXT=; PATCH=/home/dev/local/cfgloop/r29/pair/work/pair.patch
while [ $# -gt 0 ]; do
  case "$1" in
    --dry) DRY=1;;
    --text) TEXT=$2; shift;;
    -*) echo "install_pair.sh [--dry] [--text FILE] [PATCH]" >&2; exit 2;;
    *) PATCH=$1;;
  esac
  shift
done
[ -e $H/llm/start_time ] && { echo "install_pair: llm has started: nothing touched"; exit 1; }
[ -s "$PATCH" ] || { echo "install_pair: $PATCH is not there (or empty): nothing to install"; exit 1; }
[ -z "$TEXT" ] || [ -s "$TEXT" ] || { echo "install_pair: --text $TEXT is not there"; exit 1; }
[ -d $V/tree/torch/vm ] && [ -s $V/config.py ] || { echo "install_pair: $V is not side vm's directory"; exit 1; }
PATCH=$(readlink -f "$PATCH")
SUM=$(sha256sum "$PATCH" | cut -d' ' -f1)
STAMP=$(date -u +%m%d_%H%M%S)
W=$H/work_setup/start11/pair_before/$STAMP
echo "install_pair: $PATCH (sha256 $SUM, $(grep -c '^+++ ' "$PATCH") file(s)) into $V/tree$([ -n "$TRIAL" ] && echo ' (A TRIAL on a copy)')"

# ---- 0. the strip level, and the files by kind
P=
for p in 0 1 2 3; do
  ok=1; n=0
  while read -r f; do
    f=$(echo "$f" | cut -d/ -f$((p + 1))-)
    n=$((n + 1))
    case "$f" in torch/*|test/*|engine/*|rust/*|hill_config.py) ;; *) ok=; break;; esac
  done < <(grep '^+++ ' "$PATCH" | sed 's/^+++ //; s/\t.*//')
  [ -n "$ok" ] && [ $n -gt 0 ] && { P=$p; break; }
done
[ -n "$P" ] || { echo "install_pair: REFUSED: the patch's paths are not the state's (torch/..., test/..., engine/..., rust/..., hill_config.py) under any of -p0 to -p3:"; grep '^+++ ' "$PATCH" | head -5; exit 1; }
FILES=$(grep '^+++ ' "$PATCH" | sed 's/^+++ //; s/\t.*//' | cut -d/ -f$((P + 1))-)
TREEF=$(echo "$FILES" | grep -v '^hill_config.py$' || true)
CONF=$(echo "$FILES" | grep '^hill_config.py$' || true)
echo "install_pair: -p$P; in the tree: $(echo "$TREEF" | grep -c . || true) file(s) ($(echo "$TREEF" | grep -c '^engine/' || true) of the engine, $(echo "$TREEF" | grep -c '^rust/' || true) of the crate of passes, $(echo "$TREEF" | grep -c '^test/' || true) tests, $(echo "$TREEF" | grep -c '^torch/' || true) Python and text of torch/); the configuration: $([ -n "$CONF" ] && echo "hill_config.py has a part" || echo "no part")"
echo "$TREEF" | sed 's/^/    /'
for f in $TREEF; do  # a path the patch writes through a link would change what the link leads to
  [ -L "$V/tree/$f" ] && { echo "install_pair: REFUSED: $V/tree/$f is a link ($(readlink "$V/tree/$f")): a patch is applied to files of the tree"; exit 1; }
done

# ---- 1. the tree's part: every hunk must apply
# patch(1) cannot leave a file out: the patch is cut into the tree's part and the configuration's part first
mkdir -p $H/work_setup/start11/tmp
TP=$H/work_setup/start11/tmp/pair_tree_$STAMP.patch; CP=$H/work_setup/start11/tmp/pair_config_$STAMP.patch
python3 -I - "$PATCH" "$TP" "$CP" $P <<'PY'
import re, sys
src, tree, conf, p = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
text = open(src, errors="surrogateescape").read()
# a file's part begins at its `diff ` line where the patch has such lines, else at its `--- ` line (one that a `+++ ` line follows)
parts = re.split(r"(?m)^(?=diff )", text) if re.search(r"(?m)^diff ", text) else re.split(r"(?m)^(?=--- [^\n]*\n\+\+\+ )", text)
out = {"tree": [], "conf": []}
for part in parts:
    m = re.search(r"(?m)^\+\+\+ (\S+)", part)
    if not m:
        continue
    name = "/".join(m.group(1).split("/")[p:])
    out["conf" if name == "hill_config.py" else "tree"].append(part)
open(tree, "w", errors="surrogateescape").write("".join(out["tree"]))
open(conf, "w", errors="surrogateescape").write("".join(out["conf"]))
PY
if [ -s $TP ]; then
  if ! (cd $V/tree && patch -p$P --dry-run --forward --batch < $TP) > $TP.dry 2>&1; then
    echo "install_pair: REFUSED: the patch does not apply to $V/tree (it is not the state the patch was made against, or the patch is in already). NOTHING WAS CHANGED:"; grep -v "^checking file" $TP.dry | head -20; exit 1
  fi
  echo "install_pair: every hunk of the tree's part applies ($(grep -c '^checking file' $TP.dry) file(s))"
fi
CONF_HOW=none
if [ -s $CP ]; then
  cp $V/config.py $CP.config.py
  if patch --batch --forward -o $CP.out $CP.config.py < $CP > $CP.dry 2>&1 && ! grep -q "huge_code()" $CP.out; then CONF_HOW=applies; else CONF_HOW=by_hand; fi
  echo "install_pair: the configuration's part: $([ $CONF_HOW = applies ] && echo "applies to config.py as it is, and the result does not call host.huge_code()" || echo "DOES NOT apply to this climb's start configuration (or would bring host.huge_code() back): it will NOT be installed")"
fi
[ -n "$DRY" ] && { echo "install_pair: --dry: nothing changed"; exit 0; }

# ---- what was there, kept
mkdir -p $W/tree
for f in $TREEF; do [ -e "$V/tree/$f" ] && { mkdir -p "$W/tree/$(dirname "$f")"; cp -p "$V/tree/$f" "$W/tree/$f"; }; done
cp -p $V/config.py $V/start_config.py $V/start_state.txt $V/README.md $W/ 2> /dev/null || true
cp "$PATCH" $W/pair.patch
[ -s $TP ] && (cd $V/tree && patch -p$P --forward --batch < $TP) > $W/patch.out 2>&1
echo "install_pair: the tree's part is applied ($W/patch.out; what was there: $W/tree)"

# ---- 2. the configuration
if [ $CONF_HOW = applies ]; then
  cp $CP.out $V/config.py.new && mv $V/config.py.new $V/config.py && cp $V/config.py $V/start_config.py
  echo "install_pair: config.py and start_config.py are the start configuration with the patch's part"
elif [ $CONF_HOW = by_hand ]; then
  cp $CP $W/hill_config.part.patch
  echo "install_pair: !!!!! THE CONFIGURATION'S PART IS NOT INSTALLED: $W/hill_config.part.patch. Edit $V/config.py by hand (no call of host.huge_code()), then cp $V/config.py $V/start_config.py !!!!!"
fi

# ---- 3. what must be rebuilt
BUILT=
if echo "$TREEF" | grep -q '^engine/'; then
  if [ -n "$TRIAL" ]; then echo "install_pair: (a trial: the engine is NOT built)"; else
    (source $H/work_setup/start11/sides_lib.sh && own_engine_links $V/tree) || { echo "install_pair: the links of tree/torch/_rust could not be made (a new file of the crate): look at it before building"; exit 1; }
    bash $V/build_rs.sh; BUILT="$BUILT engine"
  fi
fi
if echo "$TREEF" | grep -q '^rust/'; then
  if [ -n "$TRIAL" ]; then echo "install_pair: (a trial: the crate of passes is NOT built)"; else bash $V/build_pass.sh; BUILT="$BUILT passes"; fi
fi
[ -n "$BUILT" ] && echo "install_pair: built:$BUILT" || echo "install_pair: nothing to build (no file of the engine or of the crate of passes changed)"

# ---- 4. the record
{ echo "ALSO INSTALLED before the start, by work_setup/start11/install_pair.sh on $(date -u +%FT%TZ): the kernel pass of $PATCH"
  echo "    (sha256 $SUM), into the tree: $(echo "$TREEF" | tr '\n' ' ')"
  echo "    the configuration: $([ $CONF_HOW = applies ] && echo "the patch's part of hill_config.py, applied to the start configuration" || { [ $CONF_HOW = by_hand ] && echo "the patch's part of hill_config.py was NOT applied by the script (see config.py)" || echo "unchanged"; })"; } >> $V/start_state.txt
if [ -n "$TEXT" ]; then
  python3 -I - $V/README.md "$TEXT" <<'PY'
import sys
path, text = sys.argv[1], open(sys.argv[2]).read().rstrip("\n")
s = open(path).read()
a, b = "<!-- KERNEL PASS TEXT", "<!-- END OF KERNEL PASS TEXT -->"
i = s.index(a); i = s.index("\n", i) + 1; j = s.index(b)
body = ("- A KERNEL PASS ADDED TO YOUR TREE BEFORE THE START (it was not in your last state of the tenth climb; your start\n"
        "  row was taken with your tree as it is now). In its author's words:\n\n" + "\n".join(("      " + l).rstrip() for l in text.split("\n")) + "\n\n")
open(path, "w").write(s[:i] + body + s[j:])
print(f"install_pair: README.md: {len(text.splitlines())} lines of the pass's text are in the marked place")
PY
fi

# ---- 5. what has to be run again
{ echo "WHAT HAS TO BE RUN AGAIN after install_pair.sh ($(date -u +%FT%TZ)); every command from $H:"
  echo "  1. the skill text of the side is a copy of the package in its tree:   bash work_setup/start11/12_put_texts.sh llm"
  echo "  2. the tests of what the patch touched, class by class (CPU; then --device cuda --task llm for the GPU's), e.g.:"
  for t in $(echo "$TREEF" | grep '^test/.*\.py$' | sed 's#^test/##; s#\.py$##'); do
    echo "       python3 -I tools/class_tests.py --tree llm/vm/tree --boot llm/vm/boot --file $t --out work_setup/start11/pair_tests/$t --cores CORES --list   (then without --list, or one class: python test/$t.py CLASS through run)"
  done
  echo "  3. the start state's checks (the compiler's checksum changed: start_checks.json counts as NOT CHECKED now):"
  echo "       bash tools/checkstart.sh llm vm --untimed      (programs, both parts; probe and decode: untimed jobs)"
  echo "       bash tools/checkstart.sh llm vm --speed        (ONE TIMED JOB)"
  echo "       bash tools/checkstart.sh llm vm --private none"
  echo "  4. the survey of the start state:                                      bash tools/surveystart.sh llm vm"
  echo "  5. the step's time by kernel for the README's table: on THIS tree (the table of the tree as it was is not this one's)"
  [ -n "$TEXT" ] || echo "  6. the pass's own words into llm/vm/README.md, between <!-- KERNEL PASS TEXT and <!-- END OF KERNEL PASS TEXT --> (or this script again with --text FILE on the tree as it was: it refuses a patch that is in)"
  echo "  7. the briefs (they name nothing of this; the check is free):          python3 -I tools/mkprompts.py --check llm seq2seq"
  echo "  8. the start rows are taken AFTER all of this (bash tools/startrows.sh llm), then bash tools/preflight11.sh llm"
  echo "  To take it out again: every file as it was is in $W (tree/, config.py, start_config.py, start_state.txt, README.md); files the patch ADDED are listed in $W/patch.out."; } | tee $W/AGAIN.txt
