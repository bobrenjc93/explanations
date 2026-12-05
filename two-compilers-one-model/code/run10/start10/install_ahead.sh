#!/bin/bash
# install_ahead.sh [--dry]: the coordinator's step 1 of docs/START10.md: installs the accepted engine change "run
# ahead" (the tree of /home/dev/local/cfgloop/r29/ahead, files of its work/FILES.txt) into side vm's tree of task
# llm: crate files into tree/engine/torch/_rust, Python into tree/torch, tests into tree/test; re-points the links
# of tree/torch/_rust (which the tests that read the engine's source follow) at the side's own crate for the changed
# files; builds the engine with the side's build_rs.sh. Refuses when a file of the side's tree is neither the
# base's nor already the change's (somebody else changed it).
set -e
H=/home/dev/local/hill10; V=$H/llm/vm; A=/home/dev/local/cfgloop/r29/ahead; B=/home/dev/local/g/pytorch
DRY=$1
n=0
while read -r f; do
  [ -n "$f" ] || continue
  case "$f" in
    torch/_rust/*) src=$A/tree/engine/$f; dst=$V/tree/engine/$f ;;
    *)             src=$A/tree/$f;        dst=$V/tree/$f ;;
  esac
  base=$B/$f; last=$H/work_setup/start10/installed_last/$f
  [ -f "$src" ] || { echo "install_ahead: MISSING source $src"; exit 1; }
  if [ -e "$dst" ]; then
    last=$H/work_setup/start10/installed_last/$f   # what this script installed last (a re-install after a further engine change)
    if [ -f "$base" ]; then cmp -s "$dst" "$base" || cmp -s "$dst" "$src" || cmp -s "$dst" "$last" || { echo "install_ahead: REFUSED: $dst is neither the base's nor the change's nor what was installed last"; exit 1; }
    else cmp -s "$dst" "$src" || cmp -s "$dst" "$last" || { echo "install_ahead: REFUSED: $dst exists and the base has no such file"; exit 1; }; fi
  fi
  if [ "$DRY" = --dry ]; then echo "would install: $f"; else mkdir -p "$(dirname "$dst")"; cp --remove-destination "$src" "$dst"; mkdir -p "$(dirname "$last")"; cp "$src" "$last"; fi
  case "$f" in torch/_rust/*)
    l=$V/tree/$f
    if [ -L "$l" ]; then [ "$DRY" = --dry ] && echo "would link: $l" || ln -sfn "$dst" "$l"; else [ -e "$l" ] && echo "install_ahead: note: $l is no link (left)"; fi ;;
  esac
  n=$((n + 1))
done < $A/work/FILES.txt
echo "install_ahead: $n files"
[ "$DRY" = --dry ] && exit 0
# nothing else of the change's tree may differ from the base outside FILES.txt
extra=$( (diff -rq $B/torch/_rust $A/tree/engine/torch/_rust -x __pycache__ -x target -x '*.so'; diff -rq $B/torch/vm $A/tree/torch/vm -x __pycache__; diff -rq $B/torch/_rust_inductor $A/tree/torch/_rust_inductor -x __pycache__) 2>/dev/null | grep -E ' differ$|^Only in' | sed -e "s|$B/||g" -e "s|$A/tree/engine/||g" -e "s|$A/tree/||g" | grep -v -F -f <(sed 's|^|Files |; s|$| and |' $A/work/FILES.txt) || true)
[ -n "$extra" ] && { echo "install_ahead: the change's tree differs from the base in files that FILES.txt does not name:"; echo "$extra" | head -20; }
bash $V/build_rs.sh
sha256sum $V/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so $A/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so
