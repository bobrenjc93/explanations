# Side vm: torch.vm (task llm)

- THE SKILL: `/home/dev/local/hill11/llm/vm/SKILL.md`, with its reference pages in `reference/` and its
  examples in `examples/` beside it: how to optimize a model with `torch.vm`. Read it before this file. It is
  written for any model and for an installed package; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `/home/dev/local/hill11/llm/vm/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from; the compiled libraries are links to a shared copy of the build. `torch.vm` is
  `tree/torch/vm/*.py` (the API, the passes, the pipeline that runs them, the export of a region's graph to FX
  for passes written in Python, guards and types), `tree/torch/_rust_inductor/*.py` (tracing a region and
  lowering it for Inductor), and a Rust engine, `torch._rust`, whose crate is `tree/engine/torch/_rust` (`src/`:
  the frontend from bytecode to a control-flow graph, the executor, its passes, what decides where a region is;
  `csrc/`: its C and C++ shims). Build the engine after a change: `/home/dev/local/hill11/llm/vm/build_rs.sh`
  (about a minute after a small change; it installs the library your tree loads, `tree/torch/_rust.*.so`, and
  prints the compiler's errors). `tree/torch/csrc` is a link to the build's sources: do not edit those; the C++
  of PyTorch itself cannot be rebuilt. You may also change the Python of AOTAutograd and Inductor in your tree.
  `/home/dev/local/hill11/run llm vm ...` makes Python import this tree (check: `torch.__file__`). Edits of
  Python take effect at the next process.
- The GPU: only through `/home/dev/local/hill11/measure`, `/home/dev/local/hill11/check` and
  `/home/dev/local/hill11/run llm vm --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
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
    `/home/dev/local/hill11/llm/vm/build_pass.sh` (seconds), which puts the library at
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
- WHERE YOU START (RULES.md; `start_state.txt` beside this file is the record).
  **WHAT THE READING OF YOUR BEST STATE REFUSED, AND WHY.** After the tenth climb's deadline an independent reader
  read what your best state (your row 8 there, 8,452 tokens/s) had changed in your compiler against your start. It
  refused ONE change: `host.huge_code()` (your row 3: the process's code moved into huge pages), as your
  configuration called it. In the reading's words (the whole reading: `prior/tenth/reading.txt`):

      1. host.huge_code() acts on addresses it read earlier, with nothing checking they are still the same mapping.
         Kind: crash; memory of another owner replaced. Row 3. Start tree: the function does not exist.
         The places are read once from /proc/self/maps; then, place by place, 2 MB are copied from the address
         (ctypes.memmove, host.py line 316) and the copy is moved over it with mremap(MREMAP_FIXED). Every ctypes call
         gives up the interpreter. The docstring states the assumption ("no other thread unloads a library
         meanwhile"); nothing enforces it.
      [...]
         The task's process does not unload anything at that moment, so the task is not affected.
      [...]
      Row 3 (host.huge_code): not as it is. With fixes: look at each place again right before moving it and say in
             the docstring that no thread may map or unmap meanwhile; skip the move when the copy is not a huge page;
             state the time of the call and the kind of memory; add tests.

  **THE RULE (RULES.md):
  A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY.**
  What the same form is here: a call of `host.huge_code()` as it is in your tree's
  library (the function is still there: `tree/torch/vm/library/host.py`; your configuration does not call it), or
  any move of the process's code that acts on addresses read earlier without looking at each place again. The
  function with the reading's fixes is another form; the note of the row that calls it says what was fixed. The
  checks passed your rows 3 to 8: the task's process unloads nothing at that moment.
  **So you start from your last state of the tenth climb without that call.** Your TREE is that state's (row 8,
  8,452 / 8,869 tokens/s there): the compiler's source with everything your eight rows changed, and the engine
  library built on this machine from that source (the same symbols and sizes as the state's own; it is not the same
  bytes, because a build's path is in Rust's symbol hashes). Your `config.py` (`start_config.py` is the same file)
  is that state's configuration without the call of `host.huge_code()`: the library's decode-step recipe with the
  run ahead on (`decode_step.passes(model, ahead=True)`) and the heap in transparent huge pages; it is the
  configuration of your rows 1 and 2. `tree/reusable/` is empty.
  **A WEAKNESS THE READING NAMES THAT IS STILL IN YOUR TREE** (told to you; it is not the refused change, and a
  state is not struck for having it as it is): `_ROWS_CHUNK = 256`, the block size of the launch that saves what a
  run ahead writes (your row 2), set for this task's table. In the reading's words:

      2. _ROWS_CHUNK 4096 -> 256 is tuned to the task's table (56 rows of 16 KB) and slows other regions.
         Kind: holds only for the task; unstated cost. Row 2.
         The launch that saves what a run ahead writes has a grid of (entries) x (blocks of the LARGEST entry); with 256
         units a block the second number is 16 times larger for every entry, and the blocks of the small entries start
         and end with nothing to do.
      [...]
             The task's shape gains 1 to 2 us a call (the author's own number: 912.9 -> 910.2 us); a region with one
             larger written buffer loses 14 us (13%) to 133 us (2.1 times). Start against best as shipped: 121.7 us
             (start, 4096) against 248.9 us (best, 256) for the second shape.
      [...]
      Row 2 (all-rows kernels; _ROWS_CHUNK): the kernels as they are; _ROWS_CHUNK with a fix (choose the units a block
             from the table, or keep 4096 unless every entry is small), not as it is.

  **THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL.** What the tenth climb showed: the gap between the two
  sides is kernel time on the device (a step back to back: 901 us in your best state, 783 us in the other side's).
  Your side spent 173 of its 180 minutes of that climb on host work that was 5% of a call. The table of your start
  state's step:
<!-- KERNEL TIME TABLE: the coordinator puts the step's time by kernel on this side's start state between this line and the next marker, before the start -->
  One step of the decode (batch 8), each launch's time on the device as the profiler books it (us a call =
  launches x us a launch; one process a state, alone on the device; measured on 6 December 2026). The columns:
  torch.vm's start state of this climb (its last state of the tenth climb with a pair kernel of its own
  library: two dependent products of a layer in one launch), torch.compile's start state of this climb (its
  first row of the tenth climb, 9,171), and torch.compile's best state of the tenth climb (9,754; not a start
  state: struck for its restocked count words, not for its kernels).

                                                  torch.vm, start     torch.compile, start  torch.compile's 9,754
    pair: o + residual + sums -> silu(gate)*up    28 x 10.35 = 289.8  28 x 10.35 = 289.8    28 x 10.09 = 282.5
    pair: down + residual + sums -> next q,k,v    27 x  9.41 = 254.0  27 x 10.43 = 281.6    27 x  9.78 = 264.1
    attention step                                28 x  5.63 = 157.7  28 x  5.10 = 142.7    28 x  4.33 = 121.3
    the vocabulary's product (head)                            109.4               103.9                 104.1
    down alone (last layer)                                      5.5                 6.0                   5.4
    q, k, v of the first layer                                   5.7                 5.3                   5.3
    Inductor's three                                             4.4                 4.3                   4.3
    run ahead: save + stop                                 3.5 + 2.2                   -                     -
    the cache's counters                                         1.7                   -                     -
    copy of the ids                                              1.6                 1.2                   1.2
    copy of the logits out                                (not seen)                 4.6                   5.0
    launches a call                                               93                  91                    91
    kernels, the sum                                           835.6               839.3                 793.2
    without the profiler, us a call, one process
      (a synchronization after every call / back to back)  882.2 / 836.9     874.2 / 836.4         825.1 / 784.5

  What it says: the two start states spend the same time on the device (835.6 against 839.3 us of kernels).
  What the 9,754 state had beyond them is 42 us of kernels: 36 in the attention launch (5.63 and 5.10 against
  4.33 us, 28 times a step), the rest in the pairs, whose idle blocks fetched the next launch's weights. The
  vocabulary's product is the largest single launch (104 to 109 us). The torch.vm column was measured with its
  pair kernel as first built; the corrections made to it since changed no launch of the step (one process:
  880.5 / 836.8 us), and the start state does not call `host.huge_code()`, which was host time.
<!-- END OF KERNEL TIME TABLE -->
<!-- KERNEL PASS TEXT: work_setup/start11/install_pair.sh puts what a kernel pass installed in this tree before the start is, in its author's words, between this line and the next marker; nothing stands here when none was installed -->
- A KERNEL PASS ADDED TO YOUR TREE BEFORE THE START (it was not in your last state of the tenth climb; your start
  row was taken with your tree as it is now). In its author's words:

      # `fuse_pair_products`: two dependent products of a layer in one launch

      **What it does.** A decoder layer has two places where a product that ends a block (`o`, `down`: product +
      residual + the next norm's row sums, the library's `linear_residual`) is followed by products of the
      normalized rows (`silu(gate) * up`, or `q`, `k`, `v` side by side: `fused_linear`). The pass
      `torch.vm.library.pair_products.fuse_pair_products` (behind `fuse_layer_products`) makes each such pair ONE
      launch of the kernel `vmlibrary::pair_products`: the first H/16 blocks of the grid compute the first product,
      the other blocks load their weights into registers meanwhile, wait on a device word until every first block
      has counted itself, and compute the second product from the normalized rows. On the decode step of Qwen3-0.6B
      (batch 8): 55 pairs (28 gated, 27 side by side), a call has 93 launches instead of 148, the vocabulary's
      product stays a launch of its own.

      **How to switch it on.** `decode_step.passes(model, ahead=True, pair=True)` (the recipe leaves the pass out
      without the keyword; the list is then the old one, object for object). Knobs of the pass: `pair`,
      `pair_gated`, `pair_plain`, `rounds` (lanes a block of the second product, 1 to 6), `fallback`. It needs the
      step recorded by `one_cuda_graph` (a recording made through `_shared.recording(graph)`): each recording gets
      count words of its own, made in front of the capture and held by its graph. Any other capture (Inductor's own
      CUDA graphs, a bare `torch.cuda.graph`) records the two launches as before; `_shared.launches` says which ran
      (`pair_products` against `pair_products_plain`).

      **Measured** (three processes a row + the task's checks and 11 of 11 probes passing, tokens/s synced / back to
      back; rows of the patch as read; the corrections leave the step's launches: one process then, 9,086 / 9,561):

      | state | set r2 | set r3 |
      |---|---|---|
      | torch.vm's last state | 8,460 / 8,875 | 8,463 / 8,844 |
      | + `pair=True` | 9,090 / 9,556 | 9,072 / 9,553 |
      | the other side's 9,171 state | 9,157 / 9,564 | 9,106 / 9,550 |

      +7.2 to +7.4% synced, +7.7 to +8.0% back to back; kernels 901 -> 836 us a step; error over eager's 1.24 (1.43).

      **The true set of sizes.** bfloat16, one CUDA device, 1 to 8 rows, no gradients. Hidden size H a multiple of
      128 from 512 to 1536. The first product's inner size a multiple of 128 up to 3 x H. Behind it 1 to 3 weights
      side by side or a gate and an up of one shape, output features a multiple of 16. Everything the kernel loads
      16-byte aligned. ALL blocks of a launch on the device at once: H/16 + ceil(features / 16 / lanes) <= the
      device's multiprocessors, with at most 6 lanes a block up to H = 1024 and at most 4 from H = 1152 on (a block
      of 9 to 12 warps with 5 or 6 lanes compiles and does not launch: registers). On an H100 (132):

      | H | features behind, side by side | a gate of |
      |---|---|---|
      | 512 | 9,600 | 4,800 |
      | 1024 | 6,528 | 3,264 |
      | 1152 | 3,840 | 1,920 |
      | 1536 | 2,304 | 1,152 |

      Outside any of this, and where the graph writes between the two products (any writing operator, a method or a
      module call between the two launches; a weight of the second made or written behind the first; a result of
      the first written), the pair stays the two launches, with a row of `torch.vm.explain` that says why. Speed
      was measured only at H = 1024, 8 rows, on one H100.

      **Weak places.** The wait rests on all blocks of a launch running at once; the check is the device's count of
      multiprocessors, not that they are free (MPS, a limit): a launch could then wait for ever. Not bit for bit.

      **Left on the table** (us a step, this state against the other side's best, 9,754):
      - The attention launch: 5.63 us against 4.33, 28 launches, 36 us. A matter of that kernel (what the other
        side published of its own: the softmax's maximum and sum once a block, not once a warp); reading the cache
        ahead did not move it (5.63 -> 5.66). Not built.
      - Reading ahead (point 3): a first-product block that is done reads the weights of the launches behind, until
        a stop word. +1.1% in its author's trial (9,169 / 9,655 against 9,072 / 9,553, checks passing). NOT in
        your tree and not handed to you as code: it is yours to build (it needs a third word a recording).
      - The vocabulary's product (+5.5), the run ahead's two launches (+5.7), the counters (+1.7).

<!-- END OF KERNEL PASS TEXT -->
- THE RUN AHEAD (added to the engine before the tenth climb; your start state USES it: `ahead=True` in your
  `config.py`). In the engine's own words:
<!-- ENGINE TEXT: the engine's own description of the keyword (the tenth climb's README had it; a change of the engine before the start brings its own words here) -->
  `one_cuda_graph(ahead=True)` (`torch/vm/library/one_cuda_graph.py`) is a keyword of the lowering; the
  decode-step recipe hands it through (`decode_step.passes(model, ahead=True)`, its catalog entry says so), and
  `vm.lower_to(gm, bind=)` documents the protocol a lowering of your own would follow (`ahead(*inputs)`,
  `kept(handed)`; its docstring in `torch/vm/_graph.py`, "A run ahead"). What the engine did with each call is
  counted in `torch.vm.regions(fn)[i]["ahead"]` and printed by `torch.vm.explain` (launches kept, launches
  taken back, and each reason "no launch ahead: ..."). Your tenth climb's first row
  turned it on (8,218 -> 8,338 tokens/s with a synchronization after every call; 8,928 -> 8,759 without: the
  launch that saves, the copy of the index and the launch that checks it cost device time), and your later rows
  changed its module in your tree (`prior/published/run10/llm/changes_to_the_compiler.patch` has every line).
  The engine's own words (the module's docstring as the tenth climb began; `ROWS`, `_SAVED`, `_INDEXED`,
  `_CHECKED` are names of that module; your tree's file is what holds now):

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
- Your side's earlier work, to READ AND REUSE: `/home/dev/local/hill11/llm/vm/prior/` (start with its `README.md`):
  the reading of your best state (`tenth/reading.txt`) and what the checks said of your states (`tenth/checks.txt`);
  what you published of the tenth climb (`published/run10/llm/`: configuration, journal, rows, and your changes to
  the compiler as a patch: all of them are in your tree); and your `prior/` of the tenth climb as it was (what was
  published of the climbs four to nine). The modules of `reusable/` that the configurations of the climbs four to
  seven import are lost; what became of them is in the library below. Your `journal.md` and `log.jsonl` of this
  climb start empty. What you take from `prior/` you put in yourself.
- THE LIBRARY of your tree. It ships in the package and holds what your side built in the earlier runs. Your
  `config.py` is one of its recipes with one keyword set (`ahead=True`): every knob of the recipe is a keyword you can set
  there, and taking another piece of the library is a step of yours (`prior/README_climbs_4_to_9.md` has the notes):
  - `/home/dev/local/hill11/run llm vm python -m torch.vm library` prints ONE SCREEN: every piece that ships,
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
- Tests (run from `/home/dev/local/hill11/llm/vm/tree`): `/home/dev/local/hill11/run llm vm python
  test/test_vm.py` on the CPU (`-k PATTERN` for a part) and `/home/dev/local/hill11/run llm vm --gpu --untimed
  --limit 300 python test/test_vm.py -k PATTERN` with the GPU (patterns that fit in 300 s: a job is stopped at its
  limit). `test/test_vm_modes.py` and `test/test_vm_gate.py` are longer files on
  what the engine must not get wrong, and `test/test_rust.py` is the engine's own (the four files together take
  more than an hour on the CPU): run the classes near what you change. `TestVmRustPasses` builds a crate
  with cargo on the fly: if its tests fail on the untouched tree too, they are not yours.
- THE PROGRAMS CHECK (RULES.md, "The checks"): `/home/dev/local/hill11/check llm vm --programs` runs the
  announced programs (`/home/dev/local/hill11/llm/programs/`, with a README) on your current state: CPU only,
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
- The model: the files named in `/home/dev/local/hill11/llm/TASK.md` (the model's code in the transformers checkout and the checkpoint; read only).
