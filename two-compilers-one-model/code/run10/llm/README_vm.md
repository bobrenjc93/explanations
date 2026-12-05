# Side vm: torch.vm (task llm)

- THE SKILL: `/home/dev/local/hill10/llm/vm/SKILL.md`, with its reference pages in `reference/` and its
  examples in `examples/` beside it: how to optimize a model with `torch.vm`. Read it before this file. It is
  written for any model and for an installed package; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `/home/dev/local/hill10/llm/vm/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from; the compiled libraries are links to a shared copy of the build. `torch.vm` is
  `tree/torch/vm/*.py` (the API, the passes, the pipeline that runs them, the export of a region's graph to FX
  for passes written in Python, guards and types), `tree/torch/_rust_inductor/*.py` (tracing a region and
  lowering it for Inductor), and a Rust engine, `torch._rust`, whose crate is `tree/engine/torch/_rust` (`src/`:
  the frontend from bytecode to a control-flow graph, the executor, its passes, what decides where a region is;
  `csrc/`: its C and C++ shims). Build the engine after a change: `/home/dev/local/hill10/llm/vm/build_rs.sh`
  (about a minute after a small change; it installs the library your tree loads, `tree/torch/_rust.*.so`, and
  prints the compiler's errors). `tree/torch/csrc` is a link to the build's sources: do not edit those; the C++
  of PyTorch itself cannot be rebuilt. You may also change the Python of AOTAutograd and Inductor in your tree.
  `/home/dev/local/hill10/run llm vm ...` makes Python import this tree (check: `torch.__file__`). Edits of
  Python take effect at the next process.
- The GPU: only through `/home/dev/local/hill10/measure`, `/home/dev/local/hill10/check` and
  `/home/dev/local/hill10/run llm vm --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
  (a look, a test, a profile, a compile: shared with other untimed jobs). Each is one job of the experiment's queue,
  120 s of GPU time unless `--limit` (at most 300), and your side has one place in it (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 26-31 for everything you start through `run` and for your build scripts (6 cores: nothing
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
    `/home/dev/local/hill10/llm/vm/build_pass.sh` (seconds), which puts the library at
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
- WHERE YOU START (RULES.md; `start_state.txt` beside this file is the record): `config.py` (`start_config.py` is
  the same file) is your final configuration of the ninth climb as it was published: the library's decode-step
  recipe at its defaults (`torch.vm.library.decode_step`) and the heap in transparent huge pages
  (`torch.vm.library.host`). It imports nothing but the package's library, so it runs on this tree as it is;
  `tree/reusable/` is empty. NOT in your start state: your ninth climb's LAST row (8,296 tokens/s on the old
  machine) was this configuration with a change of two files of the library (`layer_products.py` and
  `skinny_linear.py`: the test in front of every load folded away at compile time, your journal's "ALLPAIRS").
  That change was never published and was lost with the old machine; your published journal of the ninth climb
  (`prior/published/run9/llm/journal.md`, its lines of 04:03 to 04:26) says what it was and what it gave.
- WHAT WAS ADDED TO THE ENGINE SINCE THE NINTH CLIMB. It is in your tree (the engine's source and the library your
  tree loads) and it is OFF BY DEFAULT: your start state does not use it, and turning it on is a step of yours,
  measured, checked and recorded like any other. In the engine's own words:
<!-- ENGINE TEXT: whoever installs the engine change puts the engine's own description of the keyword between this line and the next marker -->
  ONE ENGINE CHANGE, "the run ahead", built and read between the climbs (not by a side). It is a keyword of the lowering, OFF by default and OFF in your start state: `one_cuda_graph(ahead=True)`
  (`torch/vm/library/one_cuda_graph.py`); the decode-step recipe hands it through (`decode_step.passes(model,
  ahead=True)`, its catalog entry says so), and `vm.lower_to(gm, bind=)` documents the protocol a lowering of your own
  would follow (`ahead(*inputs)`, `kept(handed)`; its docstring in `torch/vm/_graph.py`, "A run ahead"). What the
  engine did with each call is counted in `torch.vm.regions(fn)[i]["ahead"]` and printed by `torch.vm.explain`
  (launches kept, launches taken back, and each reason "no launch ahead: ..."). Measured on your start configuration
  on this machine before the start, by the one who built it (one job, not exclusive, off / on / off, three rounds):
  synced 8,185 to 8,200 tokens/s off against 8,340 to 8,348 on; back to back 8,915 to 8,925 off against 8,783 to
  8,786 on (the launch that saves, the copy of the index and the launch that checks it cost device time); of 1,500
  steady calls every one was launched ahead and none taken back, results byte for byte the keyword-off run's.
  Whether and how to use it is yours to decide and to record as a step, like any other change. The engine's own
  words (the module's docstring; `ROWS`, `_SAVED`, `_INDEXED`, `_CHECKED` are names of that module):

      THE RUN AHEAD: ``one_cuda_graph(ahead=True)``. A region's entry compares
      what its trace read before its function runs, and the device waits for
      that. With ``ahead=True`` a call whose run is one replay starts the replay
      behind the function's argument checks, where the data of every constant
      is still where the recording reads it; the comparison is made meanwhile,
      and the run is kept if it holds and taken back on the device if it does
      not, where the call goes the way a miss goes (exec/region.rs, THE RUN
      AHEAD). For that, every recording begins with one launch that saves what
      the run is about to write of the region's constants (each one a graph's
      operator writes: whole, up to ``_SAVED`` bytes together, or the row at a
      position where the operator's author says so in ``ROWS``), and a second
      recorded graph puts it back. The take-back is proved at each call that
      records: whole copies of the written constants, then ONE launch on the
      tensors as they are (the run that call makes), a look at which of the
      saved ranges it changed, and the take-back, the three in one call of the
      engine's with no Python code between them, then the bytes compared. A
      recording is launched ahead only if that launch was seen to change bytes
      of every range the save names and every byte was put back: one whose
      write landed on equal bytes at the call that records is never launched
      ahead ("the proof did not see the write of ..."). A call that is not
      launched ahead (no recording yet, the call that records, a graph that
      draws numbers or indexes by a tensor's content, a replay hook, a failed
      proof, ...) runs in the order without the keyword, and
      ``torch.vm.explain`` and ``torch.vm.regions`` (``ahead``) count it by its
      reason, "no launch ahead: ...", beside the launches kept and taken back.
      Nothing on that path raises into the call or skips its run. No other
      Python thread runs between a launch and its verdict; a thread of the
      program that is inside a tensor operator at that moment can read the
      launch's bytes before they are put back.

      What stays the author's word under ``ahead=True``. Which rows a kernel
      writes: the proof sees the bytes one launch changes at the call that
      records, so a write whose place depends on the data passes it, and a
      later take-back leaves that write in place. And
      that a kernel of an operator that is not ATen's does not stop the device
      on what it reads: a run that is taken back is one the program did not
      make, on tensors as its other code left them. Of ATen's operators, a graph
      with one that indexes by a tensor's content (``_INDEXED``) or checks on
      the device the values it reads (``_CHECKED``) is not launched ahead. An
      ``aten::embedding`` is compiled with its index clamped into the table,
      and the graph hands out, as one result more, a copy of the index made
      where the embedding reads it: what the embedding read, whatever the graph
      writes in front of the read or behind it and whatever memory the index
      shares with a tensor it writes. One launch more (an ``index_select`` of
      as many rows, of that copy) stops the device at an index out of range as
      the code without the keyword does: behind a launch that is kept, and
      behind the run of a call that is not launched ahead; never behind one
      that is taken back.
<!-- END OF ENGINE TEXT -->
- Your side's earlier work, to READ: `/home/dev/local/hill10/llm/vm/prior/` (start with its `README.md`): what
  was published of it in the climbs four to nine (final configurations, start configurations, journals, official
  rows). The modules of `reusable/` that the configurations of the climbs four to seven import are lost; what
  became of them is in the library below. What you take from `prior/` you put in yourself.
- THE LIBRARY of your tree. It ships in the package and holds what your side built in the earlier runs. Your
  `config.py` is one of its recipes at its defaults: every knob of the recipe is a keyword you can set there, and
  taking another piece of the library is a step of yours (`prior/README.md` has the notes):
  - `/home/dev/local/hill10/run llm vm python -m torch.vm library` prints ONE SCREEN: every piece that ships,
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
  - To know where the time is: `TORCH_VM_PROF=PATH` (`PROF.md` beside this file says how it is switched on here; the report's `NEXT:` line names the largest part of a step;
    with `TORCH_VM_PROF_KERNELS=3` each kernel's time inside the step); `python -m torch.vm numbers` measures
    what an entry, a replay and a launch cost on this machine, with spreads.
  - Before you hand a state in: `torch.vm.check(compiled, reference, inputs)` runs it against the program as
    written under 23 changes made after warm-up (weights, hooks, modules, shapes, modes) and names each one it
    does not follow (`python -m torch.vm check`).
- Documentation: the docstring of `tree/torch/vm/__init__.py` (the model: passes, regions, guards, versions)
  and of each pass in `tree/torch/vm/passes.py`; the tests are the examples.
- Tests (run from `/home/dev/local/hill10/llm/vm/tree`): `/home/dev/local/hill10/run llm vm python
  test/test_vm.py` on the CPU (`-k PATTERN` for a part) and `/home/dev/local/hill10/run llm vm --gpu --untimed
  --limit 300 python test/test_vm.py -k PATTERN` with the GPU (patterns that fit in 300 s: a job is stopped at its
  limit). `test/test_vm_modes.py` and `test/test_vm_gate.py` are longer files on
  what the engine must not get wrong, and `test/test_rust.py` is the engine's own (the four files together take
  more than an hour on the CPU): run the classes near what you change. `TestVmRustPasses` builds a crate
  with cargo on the fly: if its tests fail on the untouched tree too, they are not yours.
- THE PROGRAMS CHECK (RULES.md, "The checks"): `/home/dev/local/hill10/check llm vm --programs` runs the
  announced programs (`/home/dev/local/hill10/llm/programs/`, with a README) on your current state: CPU only,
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
- The model: the files named in `/home/dev/local/hill10/llm/TASK.md` (the model's code in the transformers checkout and the checkpoint; read only).
