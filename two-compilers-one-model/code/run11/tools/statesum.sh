#!/bin/bash
# statesum.sh DIR: one checksum of the state a side's directory DIR (TASK/SIDE) holds as its configuration: config.py
# and every file of tree/reusable/ (names and contents; bytecode aside). tools/putstart.sh writes it into
# start_state.txt, tools/checkstart.sh into start_checks.json, and tools/startrows.sh compares the two with the
# directory as it is: a start state that was changed after its checks is not measured as checked.
# It does NOT cover the compiler's source in the tree (torch/, the engine): a correction made there is followed by
# tools/checkstart.sh again by whoever made it.
# New in hill9: `statesum.sh DIR compiler` is one checksum of the COMPILER the directory holds: every Python file of
# tree/torch and, for torch.vm, the engine library the tree loads (tree/torch/_rust.*.so). tools/checkstart.sh
# writes it into start_checks.json with the programs check, and a start state whose compiler was changed after
# its checks counts as not checked (in hill8 that was left to whoever made the correction).
D=${1:?statesum.sh DIR [compiler]}
[ -f "$D/config.py" ] || { echo "statesum: $D/config.py is not there" >&2; exit 2; }
cd "$D" || exit 2
if [ "$2" = compiler ]; then
  [ -d tree/torch ] || { echo "statesum: $D/tree/torch is not there" >&2; exit 2; }
  { find tree/torch -type f -name "*.py" -not -path "*/__pycache__/*" | LC_ALL=C sort | xargs -r sha256sum
    for so in tree/torch/_rust.*.so; do [ -e "$so" ] && sha256sum "$so"; done
  } | sha256sum | cut -d' ' -f1
  exit 0
fi
{ sha256sum config.py
  [ -d tree/reusable ] && find tree/reusable -type f -not -path "*/__pycache__/*" -not -name "*.pyc" | LC_ALL=C sort | xargs -r sha256sum
} | sha256sum | cut -d' ' -f1
