# Task `yolov3`

What is measured: the throughput of TorchBench `yolov3` inference, in images per second, set up as the PyTorch
performance dashboard sets the model up: eval mode, batches of 8 images of 3x384x512, bfloat16,
`torch.no_grad()`, one H100. The model: `/home/dev/local/g/benchmark/torchbenchmark/models/yolov3` (read only).

How the callable is called: `fn = build(model, example_inputs)` in your `config.py`; then `fn(x)` under
`torch.no_grad()` with `x` one of four batches, after a warm-up of at least 300 calls; 400 timed calls, each
followed by a `torch.cuda.synchronize()` (the headline number); then the same 400 calls back to back, in blocks
of 40 with one `torch.cuda.synchronize()` per block, the caller keeping the 40 results until then (the second
number; RULES.md, "Measuring"). `/home/dev/local/hill5/yolov3/bench.py` is the whole of it.

<!-- start rows: written by tools/fill_start.py -->
Where each side starts (official measurements on this machine, taken before the start; images/s with a
synchronization after every call / without one):
- eager: about 793 / 788 (770 to 814 in the processes of the four measurements).
- `torch.compile`: the dashboard's configuration 2,028 / 2,048 (the curve's origin); its final configuration of the fourth
  climb, on this build, 4,254 / 4,920 (the state its tree and `config.py` are in at the start).
- `torch.vm`: the dashboard's configuration 651 / 656 (the curve's origin); its final configuration of the fourth
  climb, on this build, 4,033 / 4,680 (the state its tree and `config.py` are in at the start).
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

`/home/dev/local/hill5/check yolov3 SIDE` runs 1 and 2 on your current state (about ten minutes of the GPU, behind
the lock, nothing recorded); `/home/dev/local/hill5/check yolov3 SIDE --speed` runs 4 (about four minutes, the
GPU to itself). Use them when a step could change results, what is followed, or what happens after another
shape. The scripts are in `/home/dev/local/hill5/yolov3/acc/` (you may read them; you may not change them).

## What the fourth climb on this task showed

- Both compilers ended with the whole forward as one graph run as a CUDA graph and with kernels of their own
  swapped in by graph passes (convolution + batch norm + LeakyReLU (+ the residual add) as one fused cuDNN kernel,
  its engine configuration timed per layer): `torch.compile` 4,253 images/s (from 1,966), `torch.vm` 4,145 (from
  665), with a synchronization after every call.
- Where a call's time went at the end of your side's climb, and what your side said it would do next, is in your
  brief and in `prior/climb4/summary.md`.

## What the three climbs before it showed (from their journals and logs)

- Both compilers end with the whole forward as one Inductor graph run as a CUDA graph, and from there both sit on
  the same plateau, about 3,100 to 3,200 images/s: the call is bound by the GPU's kernels (about 2.2 to 2.4 ms of
  kernels per call of 8 images), and options and graph rewrites were worth 0.4% to 4% each.
- Of the kernel time about 60% is cuDNN convolution and about 22% is batch norm + LeakyReLU kernels that run at
  memory bandwidth (they read and write the whole activation again after the convolution wrote it).
- The one step past the plateau in any climb was a kernel written by the agent and swapped in by a graph pass:
  convolution + batch norm + LeakyReLU (+ the residual add) as one fused cuDNN kernel: 3,234 to 3,476 images/s
  when it went in and 4,507 with its tuning (the engine configuration timed per layer, padded channels) and two
  smaller passes.
- What ended a region or a graph on this model was Python the compiler could not see through: the detection
  layers store their grids on the module in `forward` (`self.grid`, `self.ng`, `self.nx`), which cost torch.vm its
  whole-forward region until the stores were handled, and cost torch.compile guards, recompiles and (with
  freezing) the compiled code itself.
