# Side tc: torch.compile (task llm)

- THE SKILL: `/home/dev/local/hill11/llm/tc/SKILL.md`: how to optimize a model with `torch.compile`. Read it
  before this file. It is written for any model; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `/home/dev/local/hill11/llm/tc/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from (Dynamo in `_dynamo`, AOTAutograd in `_functorch`, Inductor in `_inductor`);
  the compiled libraries are links to a shared copy of the build. `/home/dev/local/hill11/run llm tc ...` makes
  Python import this tree (check: `torch.__file__`). Edits take effect at the next process. `tree/torch/csrc` is
  a link to the build's sources: do not edit those; the C++ cannot be rebuilt.
- The GPU: only through `/home/dev/local/hill11/measure`, `/home/dev/local/hill11/check` and
  `/home/dev/local/hill11/run llm tc --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
  (a look, a test, a profile, a compile: shared with other untimed jobs). Each is one job of the experiment's queue,
  120 s of GPU time unless `--limit` (at most 300), and your side has one place in it (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 20-25 for everything you start through `run` (6 cores: nothing wider), untimed GPU jobs
  included, and for the processes of your measurements while they compile and warm up (beside whatever you run
  there then); they are timed, as your timed GPU jobs run, on the shared timing cores.
- Tests (run from `/home/dev/local/hill11/llm/tc/tests`, which has the test files of that commit):
  `/home/dev/local/hill11/run llm tc python test/dynamo/test_misc.py` and
  `/home/dev/local/hill11/run llm tc python test/dynamo/test_modules.py` on the CPU;
  `/home/dev/local/hill11/run llm tc --gpu --untimed --limit 300 python test/inductor/test_torchinductor.py
  GPUTests -k PATTERN` for what you changed in Inductor (pick patterns that fit in 300 s: a job is stopped at
  its limit, and a longer run is several jobs).
- THE PROGRAMS CHECK (RULES.md, "The checks"): `/home/dev/local/hill11/check llm tc --programs` runs the
  announced programs (`/home/dev/local/hill11/llm/programs/`, with a README) on your current state: CPU only,
  your own cores, no queue, about a minute. Each program is compiled by `torch.compile` of YOUR tree (the
  `aot_eager` backend: the front end, its guards and AOTAutograd; no Inductor code, no CUDA graph) with the
  compiler-level settings READ from your `config.py` and the modules of `tree/reusable/`: every assignment of a
  Python literal to an attribute of `torch._dynamo.config`, `torch._inductor.config` or `torch._functorch.config`
  (`torch._dynamo.config.NAME = True`), wherever it stands. It prints the settings it took over and what it could
  not take over (a value that is not a literal, the arguments of `torch.compile`, a `.patch(...)`, declarations
  about the model's own tensors): write an option you turn on as such an assignment, or the check does not see it
  and whoever reads your state after the deadline will. A tensor a program declares to stay at its address is
  handed to your compiler as `torch._dynamo.mark_static_address(t, guard=True)`.
- Kernels of your own: what is installed (install nothing):
  - Triton 3.8 (`import triton`): a `@triton.jit` kernel launched on tensors, or Inductor's own Triton templates
    and code generation (`tree/torch/_inductor/kernel/`, `codegen/triton.py`, `select_algorithm.py`);
  - the CUDA toolkit 12.8 in `/usr/local/cuda-12.8`: `bin/nvcc`, and NVRTC (`lib64/libnvrtc.so.12`) with the
    CUDA driver (`libcuda.so.1`), both through `ctypes`: `torch.cuda._compile_kernel(source, name)` in your tree
    does that (it compiles a CUDA C++ kernel at run time and returns a callable that launches it on tensors). The
    Python package `cuda.bindings` is NOT installed;
  - cuDNN 9 and cuBLAS as PyTorch has them loaded, through `ctypes` (cuDNN's backend graph API can fuse a
    convolution with the pointwise operations behind it);
  - `g++` for code on the host.
  A kernel is swapped in through `torch.compile`: an FX graph pass before Inductor (`torch._inductor.config`'s
  custom pass hooks, a pass over the graph AOTAutograd hands to the backend), a custom lowering or decomposition
  in your tree, or a custom operator the graph calls.
- WHERE YOU START (RULES.md; `start_state.txt` beside this file is the record).
  **WHAT THE READING OF YOUR BEST STATE REFUSED, AND WHY.** After the tenth climb's deadline an independent reader
  read what your best state (your row 6 there, 9,754 tokens/s) had changed against your start. It refused ONE
  change: the pool of the pair kernel's count words that RESTOCKS ITSELF (`_sync_words` in
  `reusable/small_batch.py`), which came in behind your row 1 and is in the states of your rows 2 to 6. In the
  reading's words (the whole reading: `prior/tenth/reading.txt`):

      The best state has one serious defect, new in this climb: the pair kernel's count words are used after their
      memory is freed. After 56 recordings in one process, the call hangs for good on the task's own model, and a
      replay can write into a tensor of the caller's. It is in rows 2 to 6 (448079ef3b ... b332804390); row 1
      (1e6dcf9da9, 9,171) and the start state do not have it. Everything else of this climb held up: torch/ is
      untouched, the pair kernel and the new attention kernel are bit for bit the kernels they replace, start and best
      give the same bits on the task's model, the fetch-ahead stays inside live tensors, and a take-back is exact.
      [...]
      Code path (best/reusable/small_batch.py, _sync_words, lines 726-743):
      - A recorded pair launch gets its two count words as a row of a pool tensor, `pool[0][pool[1] - 1]`. Only the
        module's dict holds that tensor: the row is a local of `_pair`, and the kernel wrapper keeps no reference.
      - Any call outside a capture replaces the pool when fewer than 1024 of its 4096 rows are left:
        `_sync_pools[device.index] = [torch.zeros(4096, 2, ...), 0]`. The old tensor's memory goes back to the
        allocator, while every earlier recording still has its address baked in.
      - The recordings' anchors (lean_cudagraph) hold the static inputs only, so nothing protects the words.
      - A replay then counts in memory that belongs to something else. Its second product's 64 blocks spin in
        `while (atomicAdd(sync, 0) != n1) { }`. A first word that starts at c != 0 ends at 64 + c and never equals 64.
      [...]
      - Row 1's _sync_words has no restock (it returns None when the pool is used up, and the two launches are
        recorded instead). The journal's "the pool of count words restocks itself outside captures (done)", written
        behind official #1, is the change that brought the defect in.
      [...]
      What it means: a process that makes 56 recordings (new weight addresses, recompiles, more callables; the checks
      make far fewer, which is why they pass) and then compiles anything again loses every earlier recording. The next
      replay never ends, torch.cuda.synchronize() never returns, and the process has to be killed. Until then a
      replay may add 64 and n2 into two int32 words of whatever tensor now lives there.
      [...]
      The one thing in this climb that is wrong for programs in general is in rows 2 to 6, beside the
      gains and not what they rest on: the restocked pool of count words (finding 1). Row 1 at 9,171 has every part
      of the pair kernel's gain without it.

  **THE RULE (RULES.md):
  A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY.**
  What the same form is here: count words whose memory can be freed, handed out again or replaced while a recording
  still has their address. A pool that every recording which uses a row of it
  keeps alive, or that is never replaced, is another form; the note of the row that brings it says how the words
  are kept. The checks passed your rows 2 to 6: they make far fewer recordings than the 56 that arm the defect.
  **So you start from your state of the tenth climb's first row** (9,171 / 9,555 tokens/s there): `config.py`
  (`start_config.py` is the same file) and the modules of `tree/reusable/` are that state's, which has the pair
  kernel and no restock (when its 4096 rows are used up, after 74 recordings of the step, later recordings record
  the two launches and run at the earlier speed: the reading's finding 3b). The compiler's source in `tree/torch`
  is the build's, unchanged. The model is the task's source as it is written.
  NOT REFUSED, and not in your start state: what your rows 2 to 6 gained beside the restock (the fetch-ahead of the
  next weights by the idle blocks, rows 2, 3, 5 and 6: 569 tokens/s together; the attention kernel's softmax once a
  block, row 4). The reading refused none of them ("Everything else of this climb held up"; of the fetch-ahead: "it
  is safe anywhere (reads inside live tensors) but tuned nowhere else"); they are yours to put back, as steps,
  measured and recorded. Your final state's modules are in `prior/published/run10/llm/reusable/`, the restock among
  them.
  **THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL.** What the tenth climb showed: the gap between the two
  sides is kernel time on the device (a step back to back: 783 us in your best state, 901 us in the other side's),
  and your gains of that climb were all on the device. The table of your start state's step:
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
- Your side's earlier work, to READ AND REUSE: `/home/dev/local/hill11/llm/tc/prior/` (start with its `README.md`):
  the reading of your best state (`tenth/reading.txt`) and what the checks said of your states (`tenth/checks.txt`);
  what you published of the tenth climb (`published/run10/llm/`: configuration, journal, rows, and the modules of
  your final state's `reusable/`); and your `prior/` of the tenth climb as it was (what was published of the climbs
  four to nine; `restoration/`, whose `SUMMARY.txt` is the map of the modules the tenth climb started from). Your
  `journal.md` and `log.jsonl` of this climb start empty. What you take from `prior/` you put in yourself.
- Useful: `TORCH_LOGS` (graph_breaks, recompiles, guards, output_code, perf_hints),
  `TORCH_COMPILE_DEBUG=1`, `torch._dynamo.utils.counters`, `torch._dynamo.explain`, `torch.profiler`, the
  docstrings and comments of `tree/torch/_inductor/config.py` and `tree/torch/_dynamo/config.py`.
- The model: the files named in `/home/dev/local/hill11/llm/TASK.md` (the model's code in the transformers checkout and the checkpoint; read only).
