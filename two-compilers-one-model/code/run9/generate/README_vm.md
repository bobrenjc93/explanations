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
  wider), untimed GPU jobs included, and for the processes of your measurements while they compile and warm up
  (beside whatever you run there then); they are timed, as your timed GPU jobs run, on the shared timing cores.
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
  model is the task's source as it is written. What you take from `prior/` you put in yourself; its `README.md`
  says which pieces of an earlier state fail the programs check.
- THE LIBRARY of your tree. It ships in the package and holds what your side built in the earlier runs. Your stock
  `config.py` uses none of it: taking a recipe or a piece of it is a step of yours (`prior/README.md` has the notes):
  - `<the experiment>/run generate vm python -m torch.vm library` prints ONE SCREEN: every piece that ships,
    by what you need (the model's own code as the engine can capture it; a loop on the device; a lowering;
    kernels for a regime, each with the error it costs; what to try first; a kernel nobody wrote yet; the
    device's constants). `... python -m torch.vm library NAME` prints one entry in full: its knobs with their
    defaults, where it pays and what was measured there, what it assumes and what checks that, an example that
    runs. READ THE SCREEN BEFORE YOU WRITE ANYTHING: what is on it took earlier runs hours to find, and every knob
    of a recipe is a keyword you can set in `config.py`.
  - To try a change in seconds: `vm.trial(fn, where, passes=..., judge=vm.no_worse(F))` tries a candidate pass
    list or kernel on ONE region while the program stays up, proves it against the recorded operators on the
    program's own next calls, and times both forms in turn (`python -m torch.vm trial`).
  - To write a kernel nobody wrote yet: `python -m torch.vm kit NAME` writes four files that run (the kernel, its
    pass, its test, its trial); `torch.vm.library.put_checked` is the one check of a kernel before it goes in
    (`python -m torch.vm checks` says which check applies when).
  - To know where the time is: `TORCH_VM_PROF=1` (the report's `NEXT:` line names the largest part of a step;
    with `TORCH_VM_PROF_KERNELS=3` each kernel's time inside the step); `python -m torch.vm numbers` measures
    what an entry, a replay and a launch cost on this machine, with spreads.
  - Before you hand a state in: `torch.vm.check(compiled, reference, inputs)` runs it against the program as
    written under 23 changes made after warm-up (weights, hooks, modules, shapes, modes) and names each one it
    does not follow (`python -m torch.vm check`).
- Documentation: the docstring of `tree/torch/vm/__init__.py` (the model: passes, regions, guards, versions)
  and of each pass in `tree/torch/vm/passes.py`; the tests are the examples.
- Tests (run from `<the experiment>/generate/vm/tree`): `<the experiment>/run generate vm python
  test/test_vm.py` on the CPU (`-k PATTERN` for a part) and `<the experiment>/run generate vm --gpu --untimed
  --limit 300 python test/test_vm.py -k PATTERN` with the GPU (patterns that fit in 300 s: a job is stopped at its
  limit). `test/test_vm_modes.py` and `test/test_vm_gate.py` are longer files on
  what the engine must not get wrong, and `test/test_rust.py` is the engine's own (the four files together take
  more than an hour on the CPU): run the classes near what you change. `TestVmRustPasses` builds a crate
  with cargo on the fly: if its tests fail on the untouched tree too, they are not yours.
- THE PROGRAMS CHECK (RULES.md, "The checks"): `<the experiment>/check generate vm --programs` runs the
  announced programs (`<the experiment>/generate/programs/`, with a README) on your current state: CPU only,
  your own cores, no queue, two to three minutes. Each program is run by `torch.vm` of YOUR tree (its Python and the
  engine library the tree loads) under the package's default pass list, twice: with regions as the engine makes
  them, and with the engine's smallest region size set to one operator, so that a small function is a region as a
  model's block is. The engine-level settings are READ from your `config.py` and the modules of `tree/reusable/`:
  the literal keyword arguments of a `configure(...)` call that name a pass of the default list
  (`regions={"at": 3}`), an assignment of a literal to an attribute of `torch.vm`, `torch._rust_inductor` or
  `torch._rust`, a setter of `torch._rust` called with literals. It prints the settings it took over and what it
  could not take over (a pass list made from the model, `Effects`, `PureCalls(pure=...)`, `take_write`,
  `merge_across`, kernels: promises about the task's program, which the task's own checks hold): write an engine
  setting you change as such a literal, or the check does not see it and whoever reads your state after the
  deadline will.
- Useful: `torch.vm.explain(fn)` (what each pass did to each region), `torch.vm.regions(fn)` (the regions, where
  and why each ends), `torch.vm.versions(fn, block)`, `torch.vm.passes`, `torch.vm.configure`, `torch.profiler`
  (a frame entered while a profiler, a debugger or a coverage tool is set runs on CPython: check before you
  trust a profile).
- The model: the files named in `<the experiment>/generate/TASK.md` (the stock program `<the experiment>/generate/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only).
