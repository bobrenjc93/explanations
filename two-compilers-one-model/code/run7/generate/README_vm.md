# Side vm: torch.vm (task generate)

- THE SKILL: `<the experiment>/generate/vm/SKILL.md`, with its reference pages in `reference/` and its
  examples in `examples/` beside it: how to optimize a model with `torch.vm`. Read it before this file. It is
  written for any model and for an installed package; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `<the experiment>/generate/vm/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from; the compiled libraries are links to a shared copy of the build. `torch.vm` is
  `tree/torch/vm/*.py` (the API, the passes, the pipeline that runs them, the export of a region's graph to FX
  for passes written in Python, guards and types), `tree/torch/_rust_inductor/*.py` (tracing a region and
  lowering it for Inductor), and a Rust engine, `torch._rust`, whose crate is `tree/engine/torch/_rust` (`src/`:
  the frontend from bytecode to a control-flow graph, the executor, its passes, what decides where a region is;
  `csrc/`: its C and C++ shims). Build the engine after a change: `<the experiment>/generate/vm/build_rs.sh`
  (about a minute after a small change; it installs the library your tree loads, `tree/torch/_rust.*.so`, and
  prints the compiler's errors). `tree/torch/csrc` is a link to the build's sources: do not edit those; the C++
  of PyTorch itself cannot be rebuilt. You may also change the Python of AOTAutograd and Inductor in your tree.
  `<the experiment>/run generate vm ...` makes Python import this tree (check: `torch.__file__`). Edits of
  Python take effect at the next process.
- The GPU: only through `<the experiment>/measure`, `<the experiment>/check` and
  `<the experiment>/run generate vm --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
  (a look, a test, a profile, a compile: shared with other untimed jobs). Each is one job of the experiment's queue,
  120 s of GPU time unless `--limit` (at most 300), and your side has one place in it (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 38-43 for everything you start through `run` and for your build scripts (6 cores: nothing
  wider), untimed GPU jobs included; measurements and timed GPU jobs run on the shared timing cores.
- THE DESIGN OF THIS BUILD, in three lines. (1) Regions are islands by default: a region is tensor work whose
  surrounding Python only reads; its entry checks what it read and its tensors' keys. (2) The canonical list
  (`vm.DEFAULT_PASSES`; `vm.FAST` is that list, `passes.static_parameters`, and Inductor with CUDA graphs) merges
  across Python that only READS or only touches objects the call itself made and dropped (module call plumbing,
  attribute loads, small helpers, shape arithmetic, exact torch context managers and decorators, throwaway
  containers). (3) A merge across a STORE into an object that already existed, across an object that escapes or
  across an opaque call is OPT-IN, per place, and is worth taking where it pays: `vm.passes.Effects()` named in
  FRONT of the list, `passes = (vm.passes.Effects(), *vm.FAST)` (the other order raises: cfg passes come before
  block passes), or the cfg passes `cfg.take_write` / `cfg.merge_across` at the places you choose. Measured on
  this build, yolov3 as it is written: 27 of 347 operators in regions and slower than eager without the stores
  pass; ONE region and 3.5 times eager with it. A write is a cut with regions on both sides, not a poison for
  the callers above it; what the engine cannot name is a cut, never a guess.
- Passes: a pass is a plain function, `(cfg: vm.Cfg) -> None` (a cfg pass: it changes what a region is) or
  `(gm: fx.GraphModule, input_types: list[vm.Type]) -> fx.GraphModule` (a block pass: it changes what a region
  computes), in the list given to `torch.vm(fn, passes=...)`; every cfg pass comes before the first block pass.
  Stock lists: `vm.DEFAULT_PASSES` (regions run as traced), `vm.FAST`.
  - What is one region: `torch.vm.regions(fn)` lists every place with its state, its operators, its runs and, for
    a place that is no region, the engine's reason in its own words; `cfg.opaque_calls()` are the calls that end
    a region and `cfg.why_opaque(call)` says why; `cfg.merge_across(call, ...)` lets a call sit in a region
    (`trace=True`: its torch operations are recorded instead of the call), `cfg.merge_blocks(entry, exit)` makes
    blocks one region, `cfg.writes()` / `cfg.take_write(write)` take ONE write to an outside object into the
    region, `passes.PureCalls(pure=(...))` declares callees that only compute, `passes.Effects()` lets every
    region hold the writes of its code (`vm.configure(vm.DEFAULT_PASSES, pure_calls={...})` changes a stock
    pass's arguments). Read `tree/torch/vm/_cfg.py`. Each of these is your promise about the program: a wrong
    one is a wrong result. What a value read out of a tensor (`.item()`, `.tolist()`, a branch on tensor data)
    does today: it ends a region, and sizes that come from such values are another graph for every new value.
    Gradients: a region that needs gradients gets its own autograd node (`passes.Autograd`, `passes.Partition`).
  - A kernel of your own for a subgraph: a block pass that returns `vm.lower_to(gm, fn)` (the region's graph
    replaced by one call of your callable) or `vm.lower_to(gm, bind=...)` (your callable is given the block's
    weights once and again when one is somewhere else); or a block pass that rewrites nodes of `gm` to call an
    operator of yours and leaves the rest to `passes.Inductor()`. Read `tree/torch/vm/_graph.py`.
  - A pass may also be written in Rust without touching the engine: the crate `tree/rust/passes` (on the crate
    `torch-vm-pass` in `tree/engine/torch/_rust/sdk`: read its `src/lib.rs`) is built by
    `<the experiment>/generate/vm/build_pass.sh` (seconds), which puts the library at
    `tree/rust/libvm_passes.so`, to be loaded with `torch.vm.load_passes(PATH)`.
- Kernels: what is installed (install nothing):
  - Triton 3.8 (`import triton`): a `@triton.jit` kernel launched on tensors, or Inductor's own Triton templates
    and code generation (`tree/torch/_inductor/kernel/`, `codegen/triton.py`);
  - the CUDA toolkit 12.8 in `/usr/local/cuda-12.8`: `bin/nvcc`, and NVRTC (`lib64/libnvrtc.so.12`) with the
    CUDA driver (`libcuda.so.1`), both through `ctypes`: `torch.cuda._compile_kernel(source, name)` in your tree
    does that (it compiles a CUDA C++ kernel at run time and returns a callable that launches it on tensors). The
    Python package `cuda.bindings` is NOT installed;
  - cuDNN 9 and cuBLAS as PyTorch has them loaded, through `ctypes` (cuDNN's backend graph API can fuse a
    convolution with the pointwise operations behind it);
  - `g++` for code on the host.
- Your side's earlier work, to READ: `<the experiment>/generate/vm/prior/` (start with its `README.md`).
  None of it is in your tree: `config.py` is the stock configuration (`start_config.py` is the same file), the
  model is the task's source as it is written.
- THE KERNEL LIBRARY of your tree (your side wrote the first versions of these by hand in the fourth climb; read
  each module's docstring before you use it; none of it is in a stock list):
  - `tree/torch/vm/cudnn_fused.py`: the block passes `fuse_convolutions` (convolution [-> batch norm on its
    running statistics] [-> LeakyReLU or ReLU] [-> + shortcut] as ONE cuDNN kernel; which of cuDNN's engines
    computes a layer is searched once per process for each layer shape, every candidate timed as the replay of a
    CUDA graph; every batch norm's scale and shift come from one kernel launch per call, `tree/torch/vm/_bn_affine.py`,
    and the pads and layout copies around a kernel are nodes of the graph) and `cascade_pools` (stride-1 max pools of one tensor as a cascade of one-dimensional pools).
    In a config: `import torch.vm.cudnn_fused as fused` and `passes = (*vm.DEFAULT_PASSES, fused.cascade_pools,
    fused.fuse_convolutions, vm.passes.static_parameters, vm.passes.Inductor({...}))`. `tree/torch/vm/_cudnn.py`
    is the binding to cuDNN and the search under it.
  - `tree/torch/vm/kernels/attention.py`: the block pass `kernels.fuse_attention` puts `grouped_attention`
    (attention over a key/value cache whose heads the model repeats, read where the cache is) in the place of each
    attention of a graph it can stand for. In a config: `from torch.vm import kernels` and
    `passes = (*vm.DEFAULT_PASSES, kernels.fuse_attention, kernels.fuse_linears, ...)`.
  - `tree/torch/vm/kernels/linear.py`: the block pass `kernels.fuse_linears` puts `small_linears` and
    `small_swiglu` (the matrix products of a few rows, as in a decode step; those of one input in one launch) in
    the place of the products they can stand for. In a config: as the line above.
  - `vm.swap_checked(gm, kernels)` with `vm.Kernel` (`tree/torch/vm/_graph.py`): what those passes are built on,
    and what a kernel pass of your own can use: each kernel is put in the place of its nodes only where it gives
    what they gave on the traced run's values (within `vm.tolerance(dtype)`, or the kernel's own `rtol`); what
    stays as traced has a row in `torch.vm.explain` (`vm.note(gm, text)` adds a row of yours).
  - The Inductor pass's own CUDA graph (`tree/torch/vm/_replay.py`): `vm.passes.Inductor({"triton.cudagraphs":
    True, ...})` records and replays ONE CUDA graph itself, in place of Inductor's tree of CUDA graphs, for a
    block compiled with grad mode off on strided tensors of one CUDA device, when it is the LAST block pass of the
    list (as in `vm.FAST`): the weights are read where they are, the other inputs are copied in, every result is
    copied out. In a config: nothing to write beyond the pass list; a block pass behind `Inductor`, or
    `cudagraph_policy` / `graph_partition` in its config, sends the block back to Inductor's tree
    (`Inductor(...).own_graphs` counts the blocks the pass ran itself).
  - A cheaper entry into a region (the engine: `tree/engine/torch/_rust/src/exec/reads.rs`, `tensor_key.rs`,
    `csrc/tensor_ffi.cpp`): the checks of a region's weights are made in one call, and the dicts a region read
    from are passed by one walk, when the region is entered. In a config: nothing to write.
- Documentation: the docstring of `tree/torch/vm/__init__.py` (the model: passes, regions, guards, versions)
  and of each pass in `tree/torch/vm/passes.py`; the tests are the examples.
- Tests (run from `<the experiment>/generate/vm/tree`): `<the experiment>/run generate vm python
  test/test_vm.py` on the CPU (`-k PATTERN` for a part) and `<the experiment>/run generate vm --gpu --untimed
  --limit 300 python test/test_vm.py -k PATTERN` with the GPU (patterns that fit in 300 s: a job is stopped at its
  limit). `test/test_vm_modes.py` and `test/test_vm_gate.py` are longer files on
  what the engine must not get wrong, and `test/test_rust.py` is the engine's own (the four files together take
  more than an hour on the CPU): run the classes near what you change. `TestVmRustPasses` builds a crate
  with cargo on the fly: if its tests fail on the untouched tree too, they are not yours.
- Useful: `torch.vm.explain(fn)` (what each pass did to each region), `torch.vm.regions(fn)` (the regions, where
  and why each ends), `torch.vm.versions(fn, block)`, `torch.vm.passes`, `torch.vm.configure`, `torch.profiler`
  (a frame entered while a profiler, a debugger or a coverage tool is set runs on CPython: check before you
  trust a profile).
- The model: the files named in `<the experiment>/generate/TASK.md` (the stock program `<the experiment>/generate/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only).
