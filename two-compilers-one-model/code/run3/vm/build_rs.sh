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
