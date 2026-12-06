#!/bin/bash
# 05_llm_vm_tree.sh: side vm's tree of task llm for the eleventh climb: A COPY OF THE TREE OF ITS LAST RECORDED STATE
# OF THE TENTH (hill10/llm/vm/states/1205_112826_b0f21acf1b: official row 8,452 / 8,869 tokens/s), which
# `measure --official` re-created there from the snapshot (git archive): the Python of torch with the library's
# changes, the engine's crate with its change (tree/engine), the engine library it was measured with, the crate of
# passes, the tests. tools/putstart.sh cannot do this (its header: the engine, the crates, the tests and the
# libraries are never installed by it), and the state does not stand on a stock overlay: the tenth's start tree had
# the "run ahead" engine change, which is not in the checkout.
# What is NOT copied: hill_config.py (the state's configuration: 08_llm_vm_start.sh installs it WITHOUT the call
# the reading refused), .gitignore (measure.py writes it with the tree's first snapshot), __pycache__.
# What is changed in the copy, and nothing else:
#   links into /home/dev/local/hill10/build   -> the same file of /home/dev/local/hill11/build (cp -a of it: equal)
#   links under torch/_rust                   -> the tree's OWN crate, relative (sides_lib.sh, own_engine_links: the
#                                                state's led to the checkout, which is at another commit since)
# The engine library stays the state's (a file) until 06_build_engine.sh builds the crate again with the side's
# build_rs.sh; that script says what it replaces.
set -e
. /home/dev/local/hill11/work_setup/start11/sides_lib.sh
STATE=/home/dev/local/hill10/llm/vm/states/1205_112826_b0f21acf1b
D=$H/llm/vm
[ -e $D/tree ] && { echo "$D/tree exists"; exit 1; }
[ -d $STATE/engine/torch/_rust ] && [ -f $STATE/torch/_rust.cpython-312-x86_64-linux-gnu.so ] || { echo "$STATE is not a vm state"; exit 1; }
mkdir -p $D/out $D/work $D/cache
cp -a $STATE $D/tree
rm -f $D/tree/hill_config.py $D/tree/hill_config_state.py $D/tree/.gitignore
find $D/tree -name __pycache__ -type d -prune -exec rm -rf {} +
python3 -I - $D/tree <<'PY'
import os, sys
tree = sys.argv[1]
old, new = "/home/dev/local/hill10/build", "/home/dev/local/hill11/build"
n = 0
for d, subdirs, files in os.walk(tree):
    for name in files + subdirs:
        p = os.path.join(d, name)
        if os.path.islink(p):
            t = os.readlink(p)
            if t == old or t.startswith(old + "/"):
                t2 = new + t[len(old):]
                if not os.path.exists(t2):
                    sys.exit(f"{t2} is not there (the link {p})")
                os.unlink(p)
                os.symlink(t2, p)
                n += 1
            elif "/hill10" in t and not os.path.relpath(p, tree).startswith("torch/_rust/"):  # those: own_engine_links, below
                sys.exit(f"a link into the tenth's directory that is not its build: {p} -> {t}")
    subdirs[:] = [s for s in subdirs if not os.path.islink(os.path.join(d, s))]
print(f"{tree}: {n} links into the tenth's build now lead into the eleventh's")
PY
own_engine_links $D/tree
boot $D/boot $D/tree
build_scripts llm
sha256sum $D/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so > $D/work/engine_library_of_the_state.sha256
echo "llm vm: the tree is the state's ($STATE); engine library $(cut -c1-16 $D/work/engine_library_of_the_state.sha256)"
