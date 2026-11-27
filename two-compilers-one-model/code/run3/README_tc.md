# Side tc: torch.compile

- Your tree: `/home/dev/local/hill3/tc/tree`. `tree/torch` is a complete copy of the Python of `torch` at the
  commit both sides start from (Dynamo in `_dynamo`, AOTAutograd in `_functorch`, Inductor in `_inductor`); the
  compiled libraries are links to a shared copy of the build. `/home/dev/local/hill3/run tc ...` makes Python
  import this tree (check: `torch.__file__`). Edits take effect at the next process. `tree/torch/csrc` is a link
  to the build's sources: do not edit those; the C++ cannot be rebuilt.
- Tests (run from `/home/dev/local/hill3/tc/tests`, which has the test files of that commit):
  `/home/dev/local/hill3/run tc python test/dynamo/test_misc.py` and
  `/home/dev/local/hill3/run tc python test/dynamo/test_modules.py` on the CPU;
  `/home/dev/local/hill3/run tc --gpu python test/inductor/test_torchinductor.py GPUTests -k PATTERN` for
  what you changed in Inductor (pick patterns that fit in the 15 minutes).
- Useful: `TORCH_LOGS` (graph_breaks, recompiles, guards, output_code, perf_hints),
  `TORCH_COMPILE_DEBUG=1`, `torch._dynamo.utils.counters`, `torch.profiler`, the docstrings and comments of
  `tree/torch/_inductor/config.py` and `tree/torch/_dynamo/config.py`.
- The model: `/home/dev/local/g/benchmark/torchbenchmark/models/yolov3` (read only).
