# Side vm: torch.vm

- Your tree: `/home/dev/local/hill3/vm/tree`. `tree/torch` is a complete copy of the Python of `torch` at the
  commit both sides start from; the compiled libraries are links to a shared copy of the build. `torch.vm` is
  `tree/torch/vm/*.py` (the API, the passes, the pipeline that runs them, the export of a region's graph to FX
  for passes written in Python, guards and types), `tree/torch/_rust_inductor/*.py` (lowering for Inductor), and
  a Rust engine, `torch._rust`, whose crate is `tree/engine/torch/_rust` (`src/`: the frontend from bytecode to
  a control-flow graph, the executor, its passes, what decides where a region is; `csrc/`: its C and C++ shims).
  Build the engine after a change: `/home/dev/local/hill3/vm/build_rs.sh` (about a minute; it installs the
  library your tree loads, `tree/torch/_rust.*.so`, and prints the compiler's errors). `tree/torch/csrc` is a
  link to the build's sources: do not edit those; the C++ of PyTorch itself cannot be rebuilt. You may also
  change the Python of AOTAutograd and Inductor in your tree. `/home/dev/local/hill3/run vm ...` makes Python
  import this tree (check: `torch.__file__`). Edits of Python take effect at the next process.
- Passes: a pass is a plain function, `(cfg: vm.Cfg) -> None` or
  `(gm: fx.GraphModule, input_types: list[vm.Type]) -> fx.GraphModule`, in the list given to
  `torch.vm(fn, passes=...)`. A pass may also be written in Rust without touching the engine: the crate
  `tree/rust/passes` (on the crate `torch-vm-pass` in `tree/engine/torch/_rust/sdk`: read its `src/lib.rs`) is
  built by `/home/dev/local/hill3/vm/build_pass.sh` (seconds; it links against neither Python nor PyTorch), which
  puts the library at `tree/rust/libvm_passes.so`, to be loaded with
  `torch.vm.load_passes("/home/dev/local/hill3/vm/tree/rust/libvm_passes.so")`.
- Documentation: the docstring of `tree/torch/vm/__init__.py` (the model: passes, regions, guards, versions)
  and of each pass in `tree/torch/vm/passes.py`; the tests are the examples.
- Tests (run from `/home/dev/local/hill3/vm/tree`): `/home/dev/local/hill3/run vm python test/test_vm.py` on the
  CPU (`-k PATTERN` for a part) and `/home/dev/local/hill3/run vm --gpu python test/test_vm.py -k PATTERN` with
  the GPU. `test/test_vm_modes.py` and `test/test_vm_gate.py` are longer files on what the engine must not get
  wrong, and `test/test_rust.py` is the engine's own (the four files together take about half an hour on the
  CPU): run the parts near what you change.
- Useful: `torch.vm.explain(fn)` (what each pass did to each region), `torch.vm.regions(fn)` (the regions, where
  and why each ends), `torch.vm.versions(fn, block)`, `torch.vm.passes`, `torch.vm.DEFAULT_PASSES`,
  `torch.vm.configure`, `torch.profiler`.
- The model: `/home/dev/local/g/benchmark/torchbenchmark/models/yolov3` (read only).
