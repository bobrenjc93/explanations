# sides_lib.sh: what 04_sides.sh and 05_llm_vm_tree.sh share (sourced). The words and the steps are the tenth's
# (hill10/work_setup/restore10/10_task_sides.sh, which says they are the third climb's setup.sh), with hill11's paths.
H=/home/dev/local/hill11
boot() { # boot DIR TREE: a sitecustomize.py that makes Python import torch from TREE
  mkdir -p $1
  cat > $1/sitecustomize.py <<PY
# This side of the experiment imports torch from its own tree: the build's finder is taken out (it maps every
# torch module to the build tree) and the tree is put first.
import sys
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
sys.path.insert(0, "$2")
PY
}
empty_reusable() { # empty_reusable TREE: the empty package, by the words of tools/putstart.sh
  mkdir -p $1/reusable
  cat > $1/reusable/__init__.py <<'PYEOF'
"""Reusable pieces of PyTorch this side wrote: modules and functions any model could use (see RULES.md,
"The model's code"). Imported as `reusable` (the tree is first on sys.path); snapshotted with the tree."""
PYEOF
}
build_scripts() { # build_scripts TASK: TASK/vm/build_rs.sh and build_pass.sh, on that side's own cores of cores.json
  local TASK=$1 D=$H/$1/vm
  local OWN=$(python3 -I -c "import json; print(json.load(open('$H/cores.json'))['$TASK']['vm'])")
  cat > $D/build_rs.sh <<SH2
#!/bin/bash
# build_rs.sh: builds the engine's Rust crate ($D/tree/engine/torch/_rust: the frontend
# from bytecode to a control-flow graph, the executor, its passes, with the C and C++ shims in csrc/) against
# the experiment's copy of the build's headers and libraries, and puts the library where the tree loads it from
# (tree/torch/_rust.*.so). About a minute after a small change. Prints the compiler's errors, if any.
# On the side's own cores ($OWN), six jobs.
set -e
H=$H
D=$D
ENV=/home/dev/local/g/pytorch-env/bin
export PATH=\$ENV:\$HOME/.cargo/bin:\$PATH
export CARGO_HOME=\$H/cargo-home PYO3_PYTHON=\$ENV/python TORCH_RUST_INCLUDE_DIR=\$H/build/include TORCH_RUST_LIB_DIR=\$H/build/lib CC=/usr/bin/cc CXX=/usr/bin/c++
mkdir -p \$D/work
if ! taskset -c $OWN cargo build --locked --offline -j 6 --release --manifest-path \$D/tree/engine/torch/_rust/Cargo.toml --target-dir \$D/target_engine > \$D/work/cargo.log 2>&1; then
  echo "build_rs: cargo build FAILED (the whole log: \$D/work/cargo.log)"
  grep -E "^(error|warning: unused|warning: use of)" -A 12 \$D/work/cargo.log | head -\${1:-80}
  exit 1
fi
SO=\$D/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so
cp \$D/target_engine/release/lib_rust.so \$SO.new && mv -f \$SO.new \$SO
echo "installed: \$SO"
SH2
  cat > $D/build_pass.sh <<SH2
#!/bin/bash
# build_pass.sh: builds the crate of passes written in Rust ($D/tree/rust/passes, on the
# crate torch-vm-pass in $D/tree/engine/torch/_rust/sdk), puts the library into the tree and prints
# the path to give to torch.vm.load_passes. The crate links against neither Python nor PyTorch and has no
# dependencies to download. On the side's own cores ($OWN).
set -e
H=$H
D=$D
export PATH=\$HOME/.cargo/bin:\$PATH
export CARGO_HOME=\$H/cargo-home
taskset -c $OWN cargo build --release --offline -j 4 --manifest-path \$D/tree/rust/passes/Cargo.toml --target-dir \$D/target 2>&1 | grep -E "^(error|warning: unused|warning: unreachable)" -A 16 | head -\${1:-80}
test \${PIPESTATUS[0]} -eq 0
cp \$D/target/release/libvm_passes.so \$D/tree/rust/libvm_passes.so.new && mv -f \$D/tree/rust/libvm_passes.so.new \$D/tree/rust/libvm_passes.so
echo "built: \$D/tree/rust/libvm_passes.so"
SH2
  chmod +x $D/build_rs.sh $D/build_pass.sh
}
own_engine_links() { # own_engine_links TREE: every link under TREE/torch/_rust leads into the tree's OWN crate, by a relative path
  # The overlay links what is not Python to the checkout (/home/dev/local/g/pytorch/torch/_rust/...). For a vm tree
  # that is wrong twice: the tests that read the engine's source (test_vm_gate.py's census) would read the
  # checkout's, which moved on 5 December and is not this tree's engine; and a write through such a link would
  # change the checkout. A RELATIVE link also holds in a recorded state (measure --official re-creates the tree
  # under states/: the link then leads into that state's own crate, not into the live tree).
  python3 -I - "$1" <<'PY'
import os, sys
tree = sys.argv[1]
pkg, crate = f"{tree}/torch/_rust", f"{tree}/engine/torch/_rust"
n = kept = 0
for d, subdirs, files in os.walk(pkg):
    for name in files + [s for s in subdirs if os.path.islink(os.path.join(d, s))]:
        p = os.path.join(d, name)
        if not os.path.islink(p):
            kept += 1
            continue
        rel = os.path.relpath(p, pkg)
        own = os.path.join(crate, rel)
        if not os.path.exists(own):
            sys.exit(f"own_engine_links: {own} is not there (the link {p} leads to {os.readlink(p)})")
        os.unlink(p)
        os.symlink(os.path.relpath(own, os.path.dirname(p)), p)
        n += 1
print(f"{pkg}: {n} links lead into the tree's own crate now (relative); {kept} files are copies")
PY
}
