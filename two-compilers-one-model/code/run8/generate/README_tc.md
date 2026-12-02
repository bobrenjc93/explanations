# Side tc: torch.compile (task generate)

- THE SKILL: `<the experiment>/generate/tc/SKILL.md`: how to optimize a model with `torch.compile`. Read it
  before this file. It is written for any model; where it and this file differ on how something is run HERE
  (paths, commands, limits, what is in your tree), this file holds. `PROF.md`, where there is one, is the profile.
- Your tree: `<the experiment>/generate/tc/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from (Dynamo in `_dynamo`, AOTAutograd in `_functorch`, Inductor in `_inductor`);
  the compiled libraries are links to a shared copy of the build. `<the experiment>/run generate tc ...` makes
  Python import this tree (check: `torch.__file__`). Edits take effect at the next process. `tree/torch/csrc` is
  a link to the build's sources: do not edit those; the C++ cannot be rebuilt.
- The GPU: only through `<the experiment>/measure`, `<the experiment>/check` and
  `<the experiment>/run generate tc --gpu ...` (a timing of your own: alone on the GPU) or `--gpu --untimed ...`
  (a look, a test, a profile, a compile: shared with other untimed jobs). Each is one job of the experiment's queue,
  120 s of GPU time unless `--limit` (at most 300), and your side has one place in it (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 32-37 for everything you start through `run` (6 cores: nothing wider), untimed GPU jobs
  included, and for the processes of your measurements while they compile and warm up (beside whatever you run
  there then); they are timed, as your timed GPU jobs run, on the shared timing cores.
- Tests (run from `<the experiment>/generate/tc/tests`, which has the test files of that commit):
  `<the experiment>/run generate tc python test/dynamo/test_misc.py` and
  `<the experiment>/run generate tc python test/dynamo/test_modules.py` on the CPU;
  `<the experiment>/run generate tc --gpu --untimed --limit 300 python test/inductor/test_torchinductor.py
  GPUTests -k PATTERN` for what you changed in Inductor (pick patterns that fit in 300 s: a job is stopped at
  its limit, and a longer run is several jobs).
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
- Your side's earlier work, to READ: `<the experiment>/generate/tc/prior/` (start with its `README.md`).
  Your START STATE is installed: `config.py` (`start_config.py` is the same file) and, where that state has them,
  the modules in `tree/reusable/` are your side's best earlier state (TASK.md names it beside its start row;
  `start_state.txt` beside this file lists what was installed, and what of that state was not). Nothing else of
  `prior/` is in your tree, and the model is the task's source as it is written.
- Useful: `TORCH_LOGS` (graph_breaks, recompiles, guards, output_code, perf_hints),
  `TORCH_COMPILE_DEBUG=1`, `torch._dynamo.utils.counters`, `torch._dynamo.explain`, `torch.profiler`, the
  docstrings and comments of `tree/torch/_inductor/config.py` and `tree/torch/_dynamo/config.py`.
- The model: the files named in `<the experiment>/generate/TASK.md` (the stock program `<the experiment>/generate/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only).
