# Task `yolov3`

What is measured: the throughput of TorchBench `yolov3` inference, in images per second, set up as the PyTorch
performance dashboard sets the model up: eval mode, batches of 8 images of 3x384x512, bfloat16,
`torch.no_grad()`, one H100. The model: `/home/dev/local/g/benchmark/torchbenchmark/models/yolov3` (read only).

How the callable is called: `fn = build(model, example_inputs)` in your `config.py`; then `fn(x)` under
`torch.no_grad()` with `x` one of four batches, after a warm-up of at least 300 calls; 400 timed calls, each
followed by a `torch.cuda.synchronize()` (the headline number); then the same 400 calls back to back, in blocks
of 40 with one `torch.cuda.synchronize()` per block, the caller keeping the 40 results until then (the second
number; RULES.md, "Measuring"). `<the experiment>/yolov3/bench.py` is the whole of it.

<!-- start rows: written by tools/fill_start.py -->
(the start rows of this climb: tools/startrows.sh TASK writes them here, before the start)
<!-- end of start rows -->

## The probes of `measure --official` (the benchmark's random weights; each against the original under eager)

A weight updated in place; a batch of another size; the timed shape again; a result kept across later calls;
a weight written through `.data`; `model.train()` (the model then returns the three raw outputs and its batch
norms use and update batch statistics) and `model.eval()` again. The outputs of the timed calls are compared with
eager's before and after the timing, with the dashboard's rule for bfloat16; and in every process each of the 440
results of the calls made back to back (40 not timed, 400 timed), kept by the caller until its block's one
synchronization, is compared by the same rule with eager's result for the input of its own call. A row that
fails one of these counts for nothing.

## The checks (all of them; run on every recorded state after the deadline)

The harness's own check says little on this model: the benchmark's weights are random, and with them the output
hardly depends on the convolutions. So:

1. Predictions with the original pretrained yolov3-spp weights on 128 COCO images: mAP@0.5 against eager's in the
   same precision, and the raw outputs against float32.
2. What the callable still follows once it is warm, each against eager, with the pretrained weights: weights
   updated in place (a convolution's weight, a batch norm's bias and running mean, the last bias); a
   convolution's weight written through `.data`; a parameter replaced by a new one; `model.train()` and back;
   another batch size; another image size; the timed shape again; an attribute of a module that is not a tensor
   edited (the slope of a LeakyReLU); every tensor of a result kept across later calls with other inputs, as
   tensors and through DLPack.
3. The same state compiled first for the benchmark's random-weight model and then, with the same compile cache,
   for the pretrained model: the second must compute with its own weights.
4. Speed afterwards: the timed shape again after a batch of another size, after images of another size and after
   a weight update: each at least 90% of the speed at first.
5. Your side's tests on every recorded state; and with your final source: training (forward, loss, backward, SGD
   step) for 300 steps against eager's loss curve.
6. A model rewrite is read against the three conditions of RULES.md ("The model's code").
7. THE PROGRAMS CHECK (RULES.md, "The checks"): a compiled function must give what the function as written
   gives. Every recorded state that changed the compiler (its source, its options, the engine) is run on a suite
   of 215 small programs that change something between two calls (a global, an attribute, a dict entry, a class,
   a hook, a parameter, a default, a closure cell, ...); the result of every call must equal the uncompiled
   function's, and a state that fails one program is struck. 91 of the programs are announced, in
   `<the experiment>/yolov3/programs/` (its README says what they are); the other 124 are of the same kinds.
   `<the experiment>/check yolov3 SIDE --programs` runs the announced ones on your current state: CPU only, your
   own cores, no job of the queue and no place in it, one to three minutes, nothing recorded.

`<the experiment>/check yolov3 SIDE` runs 1 and 2 on your current state (about ten minutes of GPU time:
each script is an untimed job of the queue with a limit of 300 s, nothing recorded); `<the experiment>/check yolov3
SIDE --speed` runs 4 (about four minutes: one timed job, the GPU to itself, limit 300 s). While `check` waits or
runs it holds your side's one place in the queue (RULES.md, "The machine"). Use them when a step could change results, what is followed, or what happens after another
shape. The scripts are in `<the experiment>/yolov3/acc/` (you may read them; you may not change them).

## Where the ninth climb starts: each side's best earlier state

The ninth climb, like the eighth, is NOT a restart. Each side starts from its best earlier state, installed before
the start: your `config.py` (the same file as `start_config.py`) and, where that state has them, the modules in your
tree's `reusable/` ARE that state; the start row above is its measurement and names it, and it passed the announced
checks above, the programs check included, before the start. `prior/` keeps everything else of the earlier climbs for reading. The model's stock source
is unchanged and stays the reference of every check.
PAIR2_START_STATE (ONE LINE TO REPLACE by the experimenter before this task is set up: the seventh and the eighth climb did not climb this task; say here, in the same words for both sides, which state each side starts from on it)

What was known about the model AS WRITTEN (TorchBench's yolov3 as it is on disk) under the stock configurations,
measured on an earlier build:
- `torch.compile` in its default mode compiles the forward as one graph (about 2.5 times eager in the fifth
  climb's start row; with freezing or CUDA graphs the detection layers' stores below cost it guards and recompiles).
- `torch.vm` under its stock list has 27 of the model's 347 operators in regions (3 region runs per call) and is
  slower than eager; with the stores pass named (`(vm.passes.Effects(), *vm.FAST)`) the whole forward is ONE region
  and about 3.5 times eager (2,743 images/s with a synchronization after every call, 2,954 without, against
  eager's 773, measured by whoever prepared the build).
- What ends a region or a graph here is Python the compiler does not see through: the detection layers store
  their grids on the module in `forward` (`self.grid`, `self.ng`, `self.nx`).

## What the six earlier climbs on this task showed

- The sixth climb, the last on this task (the seventh did not climb it), was a restart from the model as written
  and the stock configurations:
  `torch.compile` went from 1,985 to 5,007 images/s (5,157 without a synchronization after every call),
  `torch.vm` from 632 to 4,774 (5,003). What is said below is of the five before it.
- Every climb ended with the whole forward as one graph run as a CUDA graph, and from there both compilers sat
  on the same plateau, about 3,100 to 3,200 images/s: the call is bound by the GPU's kernels (about 2.2 to 2.4 ms
  of kernels per call of 8 images), and options and graph rewrites were worth 0.4% to 4% each. Of the kernel time
  about 60% is cuDNN convolution and about 22% is batch norm + LeakyReLU kernels that run at memory bandwidth.
- The one step past the plateau was a kernel written by the agent and swapped in by a graph pass: convolution +
  batch norm + LeakyReLU (+ the residual add) as one fused cuDNN kernel, its engine configuration timed per layer.
- The fourth climb (from the stock configuration, on a rewritten model) ended at `torch.compile` 4,253 images/s,
  `torch.vm` 4,145; the fifth (each side from its fourth-climb state) at `torch.compile` 4,909 with a
  synchronization after every call and 5,052 without, `torch.vm` 4,677 and 4,818; every recorded state that
  counts there passed every announced check. Your own side's states of those climbs, with their journals and
  summaries, are in your `prior/`; the other side's are not yours to read.
