#!/bin/bash
# statesum.sh DIR: one checksum of the state a side's directory DIR (TASK/SIDE) holds as its configuration: config.py
# and every file of tree/reusable/ (names and contents; bytecode aside). tools/putstart.sh writes it into
# start_state.txt, tools/checkstart.sh into start_checks.json, and tools/startrows.sh compares the two with the
# directory as it is: a start state that was changed after its checks is not measured as checked.
# It does NOT cover the compiler's source in the tree (torch/, the engine): a correction made there is followed by
# tools/checkstart.sh again by whoever made it.
D=${1:?statesum.sh DIR}
[ -f "$D/config.py" ] || { echo "statesum: $D/config.py is not there" >&2; exit 2; }
cd "$D" || exit 2
{ sha256sum config.py
  [ -d tree/reusable ] && find tree/reusable -type f -not -path "*/__pycache__/*" -not -name "*.pyc" | LC_ALL=C sort | xargs -r sha256sum
} | sha256sum | cut -d' ' -f1
