#!/bin/bash
# 03_build_src.sh: what tools/overlay.py reads as $HILL_BUILD_SRC, made for the eleventh climb as the tenth's was
# (hill10/work_setup/restore10/04_build_copy.sh, part 3: a directory tree of links to the build's install tree and
# to the checkout, install first; lib, include, bin, share, csrc one link each), and what differs since:
#   THE CHECKOUT /home/dev/local/g/pytorch MOVED on 5 December (17:50 UTC, its reflog) from 18d3510f602, the commit
#   the build was made at, to 05f24e59a11, the pull request's head ("the merged tree" of the machine's other work):
#   32 files differ (3 tests, 13 of the engine's sources, 16 under torch/vm and torch/_rust_inductor); the BUILD
#   (build/install, hill11/build) was not made again and is 18d3510's (sha256 of _C and _rust: build_src/build_sha256.txt).
# So an overlay made from this view has the Python of 05f24e59a11: that is what side vm of the NEW task starts on
# (with the engine built from the checkout's torch/_rust by the side's build_rs.sh). For a tree on THE BUILD'S STOCK
# torch (side tc of both tasks, llm's base) the 16 files under torch/ are put back as 18d3510f602 has them:
# stock_18d3510/ holds them (git show; nothing is written into the checkout).
# Reads /home/dev/local/g/pytorch; writes only under /home/dev/local/hill11/work_setup/start11.
set -e
H=/home/dev/local/hill11
REPO=/home/dev/local/g/pytorch
INST=$REPO/build/install/cp312-cp312-linux_x86_64/torch
B=$H/work_setup/start11/build_src
[ -e $B ] && { echo "$B exists"; exit 1; }
HEAD=$(git --no-optional-locks -C $REPO rev-parse HEAD)
[ "$HEAD" = 05f24e59a112c97c3467997fa4ae910f9f170f52 ] || { echo "the checkout is at $HEAD, not at 05f24e59a11: read this script's header again"; exit 1; }
[ -z "$(git --no-optional-locks -C $REPO status --short -- torch test | head -1)" ] || { echo "the checkout has changes under torch/ or test/"; exit 1; }
mkdir -p $B/tree
ln -s $REPO $B/repo
python3 -I - "$INST" "$REPO/torch" "$B/tree/torch" <<'PY'
import os, sys
inst, src, dest = sys.argv[1:4]
WHOLE = {"lib": inst, "include": inst, "bin": inst, "share": inst, "csrc": src}  # overlay.py's LINK_DIRS that the build has
os.makedirs(dest)
for name, root in WHOLE.items():
    os.symlink(os.path.join(root, name), os.path.join(dest, name))
n = 0
for root in (inst, src):  # install first: a file that is in both is linked to the install tree's
    for d, subdirs, files in os.walk(root):
        rel = os.path.relpath(d, root)
        subdirs[:] = [s for s in subdirs if s != "__pycache__" and not (rel == "." and s in WHOLE)]
        out = os.path.normpath(os.path.join(dest, rel))
        os.makedirs(out, exist_ok=True)
        for name in files:
            link = os.path.join(out, name)
            if not os.path.lexists(link):
                os.symlink(os.path.join(d, name), link)
                n += 1
print(f"{dest}: {n} files linked, {len(WHOLE)} directories linked whole")
PY
echo $HEAD > $B/commit.txt
sha256sum $H/build/*.so $H/build/lib/*.so > $B/build_sha256.txt
S=$H/work_setup/start11/stock_18d3510
mkdir -p $S
git --no-optional-locks -C $REPO diff --name-only 18d3510f602 $HEAD > $S/CHANGED_BY_05f24e59a11.txt
[ -z "$(git --no-optional-locks -C $REPO diff --name-status 18d3510f602 $HEAD | grep -v '^M')" ] || { echo "the commit adds or removes a file: this script only puts modified files back"; exit 1; }
for f in $(grep '^torch/' $S/CHANGED_BY_05f24e59a11.txt | grep -v '^torch/_rust/'); do
  mkdir -p $S/$(dirname $f)
  git --no-optional-locks -C $REPO show 18d3510f602:$f > $S/$f
done
echo "build_src: commit $HEAD; stock_18d3510: $(find $S -type f | grep -vc CHANGED) files of 18d3510f602 under torch/ (the engine's sources are not part of a tc tree)"
