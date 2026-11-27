#!/bin/bash
# setup.sh: makes both sides' trees and start configurations, an unchanged reference tree (base/tree), and a tree
# with the second climb's final torch.compile source applied (base/replay_tc/tree), from the copy of today's build
# in /home/dev/local/hill3/build (the binaries) and its Python (tools/overlay.py). Run once, before the first
# measurement. It reads the build and writes only under /home/dev/local/hill3. The binaries in build/ (the
# compiled libraries of the build, copied once by hand: `cp -rL` of its torch/lib and of the three extension
# modules in its torch/) are what every tree links to.
set -e
H=/home/dev/local/hill3
. $H/local.env   # HILL_BUILD_SRC: where today's build is (its tree/ and repo/); HILL_SRC_REPO, HILL_SRC_COMMIT: its source
export HILL_BUILD_SRC
AREA=$HILL_BUILD_SRC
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
for side in tc vm; do
  mkdir -p $H/$side/out $H/$side/work $H/$side/cache
  python3 -I $H/tools/overlay.py $H/$side/tree
  boot $H/$side/boot $H/$side/tree
done
mkdir -p $H/base/out
python3 -I $H/tools/overlay.py $H/base/tree
boot $H/base/boot $H/base/tree
python3 -I $H/tools/overlay.py $H/base/replay_tc/tree
boot $H/base/replay_tc/boot $H/base/replay_tc/tree
( cd $H/base/replay_tc/tree && git apply $H/base/run2_tc_final.patch )

# torch.compile's side gets the test files of the commit the build was made from.
mkdir -p $H/tc/tests
git -C $HILL_SRC_REPO archive $HILL_SRC_COMMIT test | tar -x -C $H/tc/tests

# torch.vm's side gets its tests and its engine: the Rust crate (tree/engine/torch/_rust, as it lies in the source
# tree: its build script looks two directories up) with build_rs.sh, which builds it against the experiment's own
# copy of the build's headers and libraries (build/include, build/lib) with the experiment's own copy of the
# crates it depends on (cargo-home), and a crate of passes written in Rust (tree/rust/passes) with build_pass.sh.
# All of it is in the tree, so that `measure --official` snapshots the sources with the libraries built from them.
mkdir -p $H/vm/tree/test $H/vm/tree/rust $H/vm/tree/engine/torch $H/cargo-home
cp $AREA/repo/test/test_vm.py $AREA/repo/test/test_vm_modes.py $AREA/repo/test/test_vm_gate.py $AREA/repo/test/test_rust.py $H/vm/tree/test/
rsync -a --exclude=target $AREA/repo/test/vm_passes $H/vm/tree/test/
rsync -a --exclude=target $AREA/repo/torch/_rust $H/vm/tree/engine/torch/
rsync -a --exclude=target $AREA/repo/test/vm_passes/ $H/vm/tree/rust/passes/
sed -i 's#path = "../../torch/_rust/sdk"#path = "../../engine/torch/_rust/sdk"#' $H/vm/tree/rust/passes/Cargo.toml
[ -d $H/cargo-home/registry ] || cp -r $HILL_CARGO_HOME/registry $H/cargo-home/
[ -d $H/build/include ] || cp -rL $HILL_CPP_INCLUDE $H/build/include
cat > $H/vm/build_rs.sh <<'SH'
#!/bin/bash
# build_rs.sh: builds the engine's Rust crate (/home/dev/local/hill3/vm/tree/engine/torch/_rust: the frontend
# from bytecode to a control-flow graph, the executor, its passes, with the C and C++ shims in csrc/) against
# the experiment's copy of the build's headers and libraries, and puts the library where the tree loads it from.
# About a minute. Prints the compiler's errors, if any.
set -e
H=/home/dev/local/hill3
ENV=/home/dev/local/g/pytorch-env/bin
export PATH=$ENV:$HOME/.cargo/bin:$PATH
export CARGO_HOME=$H/cargo-home PYO3_PYTHON=$ENV/python TORCH_RUST_INCLUDE_DIR=$H/build/include TORCH_RUST_LIB_DIR=$H/build/lib CC=/usr/bin/cc CXX=/usr/bin/c++
mkdir -p $H/vm/work
if ! taskset -c 24-31 cargo build --locked --offline -j 8 --release --manifest-path $H/vm/tree/engine/torch/_rust/Cargo.toml --target-dir $H/vm/target_engine > $H/vm/work/cargo.log 2>&1; then
  echo "build_rs: cargo build FAILED (the whole log: $H/vm/work/cargo.log)"
  grep -E "^(error|warning: unused|warning: use of)" -A 12 $H/vm/work/cargo.log | head -${1:-80}
  exit 1
fi
SO=$H/vm/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so
cp $H/vm/target_engine/release/lib_rust.so $SO.new && mv -f $SO.new $SO
echo "installed: $SO"
SH
cat > $H/vm/build_pass.sh <<'SH'
#!/bin/bash
# build_pass.sh: builds the crate of passes written in Rust (/home/dev/local/hill3/vm/tree/rust/passes, on the
# crate torch-vm-pass in /home/dev/local/hill3/vm/tree/engine/torch/_rust/sdk), puts the library into the tree and prints
# the path to give to torch.vm.load_passes. The crate links against neither Python nor PyTorch and has no
# dependencies to download.
set -e
H=/home/dev/local/hill3
export PATH=$HOME/.cargo/bin:$PATH
taskset -c 24-31 cargo build --release --offline -j 4 --manifest-path $H/vm/tree/rust/passes/Cargo.toml --target-dir $H/vm/target 2>&1 | grep -E "^(error|warning: unused|warning: unreachable)" -A 16 | head -${1:-80}
test ${PIPESTATUS[0]} -eq 0
cp $H/vm/target/release/libvm_passes.so $H/vm/tree/rust/libvm_passes.so.new && mv -f $H/vm/tree/rust/libvm_passes.so.new $H/vm/tree/rust/libvm_passes.so
echo "built: $H/vm/tree/rust/libvm_passes.so"
SH
chmod +x $H/vm/build_rs.sh $H/vm/build_pass.sh

cat > $H/tc/config.py <<'PY'
"""What is timed for the torch.compile side: build(model, example_inputs) returns the callable. Starts as the
performance dashboard's configuration: its runner compiles a function that calls the model, with the
inductor backend in its default mode and without CUDA graphs."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    return torch.compile(call)
PY
cat > $H/vm/config.py <<'PY'
"""What is timed for the torch.vm side: build(model, example_inputs) returns the callable. Starts as the
performance dashboard's configuration: the default passes, then each region the engine finds compiled by Inductor."""
import torch


def build(model, example_inputs):
    def call(*args, **kwargs):
        return model(*args, **kwargs)

    passes = (*torch.vm.DEFAULT_PASSES, torch.vm.passes.Inductor())
    return torch.vm(call, passes=passes)
PY
cp $H/tc/config.py $H/tc/start_config.py
cp $H/vm/config.py $H/vm/start_config.py
echo "trees and start configurations made"
