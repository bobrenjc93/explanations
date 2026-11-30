# Side tc: torch.compile (task generate)

- Your tree: `/home/dev/local/hill6/generate/tc/tree`. `tree/torch` is a complete copy of the Python of `torch` at
  the commit both sides start from (Dynamo in `_dynamo`, AOTAutograd in `_functorch`, Inductor in `_inductor`);
  the compiled libraries are links to a shared copy of the build. `/home/dev/local/hill6/run generate tc ...` makes
  Python import this tree (check: `torch.__file__`). Edits take effect at the next process. `tree/torch/csrc` is
  a link to the build's sources: do not edit those; the C++ cannot be rebuilt.
- The GPU: only through `/home/dev/local/hill6/measure`, `/home/dev/local/hill6/check` and
  `/home/dev/local/hill6/run generate tc --gpu ...` (a look, a test, a profile: shared with other jobs) or `--gpu-timed`
  (a timing of your own): they follow the machine's lock protocol (RULES.md, "The machine").
- Your reusable pieces (RULES.md, "The model's code"): the package `tree/reusable/` (`import reusable.NAME`), or
  a module in `tree/torch`. Both are snapshotted by `measure --official`. Everything a state needs is in
  `config.py` or in the tree: a configuration that reads files from anywhere else is not a recorded state.
- Your cores: 32-37 for everything you start through `run` (6 cores: nothing wider); measurements and GPU jobs
  run on the shared timing cores.
- Tests (run from `/home/dev/local/hill6/generate/tc/tests`, which has the test files of that commit):
  `/home/dev/local/hill6/run generate tc python test/dynamo/test_misc.py` and
  `/home/dev/local/hill6/run generate tc python test/dynamo/test_modules.py` on the CPU;
  `/home/dev/local/hill6/run generate tc --gpu python test/inductor/test_torchinductor.py GPUTests -k PATTERN` for
  what you changed in Inductor (pick patterns that fit in the 15 minutes).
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
- Your side's earlier work, to READ: `/home/dev/local/hill6/generate/tc/prior/` (start with its `README.md`).
  None of it is in your tree: `config.py` is the stock configuration (`start_config.py` is the same file), the
  model is the task's source as it is written.
- Useful: `TORCH_LOGS` (graph_breaks, recompiles, guards, output_code, perf_hints),
  `TORCH_COMPILE_DEBUG=1`, `torch._dynamo.utils.counters`, `torch._dynamo.explain`, `torch.profiler`, the
  docstrings and comments of `tree/torch/_inductor/config.py` and `tree/torch/_dynamo/config.py`.
- The model: the files named in `/home/dev/local/hill6/generate/TASK.md` (the stock program `/home/dev/local/hill6/generate/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only).
