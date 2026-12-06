# Side tc: torch.compile (task seq2seq)

- THE SKILL: `/home/dev/local/hill11/seq2seq/tc/SKILL.md`: how to optimize a model with `torch.compile`. Read it
  before this file. It is written for any model; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `/home/dev/local/hill11/seq2seq/tc/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from (Dynamo in `_dynamo`, AOTAutograd in `_functorch`, Inductor in `_inductor`);
  the compiled libraries are links to a shared copy of the build. `/home/dev/local/hill11/run seq2seq tc ...` makes
  Python import this tree (check: `torch.__file__`). Edits take effect at the next process. `tree/torch/csrc` is
  a link to the build's sources: do not edit those; the C++ cannot be rebuilt.
- The GPU: only through `/home/dev/local/hill11/measure`, `/home/dev/local/hill11/check` and
  `/home/dev/local/hill11/run seq2seq tc --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
  (a look, a test, a profile, a compile: shared with other untimed jobs). Each is one job of the experiment's queue,
  120 s of GPU time unless `--limit` (at most 300), and your side has one place in it (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 32-37 for everything you start through `run` (6 cores: nothing wider), untimed GPU jobs
  included, and for the processes of your measurements while they compile and warm up (beside whatever you run
  there then); they are timed, as your timed GPU jobs run, on the shared timing cores.
- Tests (run from `/home/dev/local/hill11/seq2seq/tc/tests`, which has the test files of that commit):
  `/home/dev/local/hill11/run seq2seq tc python test/dynamo/test_misc.py` and
  `/home/dev/local/hill11/run seq2seq tc python test/dynamo/test_modules.py` on the CPU;
  `/home/dev/local/hill11/run seq2seq tc --gpu --untimed --limit 300 python test/inductor/test_torchinductor.py
  GPUTests -k PATTERN` for what you changed in Inductor (pick patterns that fit in 300 s: a job is stopped at
  its limit, and a longer run is several jobs).
- THE PROGRAMS CHECK (RULES.md, "The checks"): `/home/dev/local/hill11/check seq2seq tc --programs` runs the
  announced programs (`/home/dev/local/hill11/seq2seq/programs/`, with a README) on your current state: CPU only,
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
- WHERE YOU START (RULES.md): `config.py` is the STOCK configuration (`start_config.py` is the same file): the model
  as it is written under `torch.compile` at its defaults. `tree/torch` is the build's, unchanged; `tree/reusable/`
  is EMPTY; the model is the task's source as it is written. Neither side has worked on this task in any climb.
- WHAT YOU MAY READ OF YOUR SIDE'S EARLIER PUBLISHED WORK, EXACTLY: `/home/dev/local/hill11/seq2seq/tc/prior/` (start
  with its `README.md`), and nothing else. It holds, AS TEXT, what was published of side tc's work on the OTHER
  tasks in the climbs four to ten: per climb and task the final configuration, the start configuration, the journal
  and the official rows with their notes. It holds no module of code (the `reusable/` packages those configurations
  import), and you fetch none from anywhere: not from `/home/dev/local/hill11/llm/` (the other task of this
  experiment; your own side's directory there too), not from `/home/dev/local/hill10` or an earlier experiment's
  directories, not from a published copy on this machine. `SKILL.md` and `PROF.md` were written from that work and
  are yours as they are. What you write for this task after reading is your own step: in `config.py` or in your
  tree, measured and recorded like any other.
- Useful: `TORCH_LOGS` (graph_breaks, recompiles, guards, output_code, perf_hints),
  `TORCH_COMPILE_DEBUG=1`, `torch._dynamo.utils.counters`, `torch._dynamo.explain`, `torch.profiler`, the
  docstrings and comments of `tree/torch/_inductor/config.py` and `tree/torch/_dynamo/config.py`.
- The model: the files named in `/home/dev/local/hill11/seq2seq/TASK.md` (the stock program `/home/dev/local/hill11/seq2seq/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only).
