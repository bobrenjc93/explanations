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
