# The checks of task `llm`, rewritten (4 December 2026): what was run, on the CPU and on the GPU

Written by the agent that rewrote the scripts. The ninth climb's `llm/acc/*.py` were lost with its machine; these
are written from `tasksrc/llm/TASK.md`, `tasksrc/llm/bench.py`, `check.py`, the tools that call the scripts
(`tools/after.sh`, `accjob.sh`, `mktask.sh`, `checkstart.sh`, `mkprior.sh`, `survey.py`, the three `patch_*.py`),
the third climb's scripts (git history of `/home/dev/local/explanations`) and the lines the two sides' journals
quote from the lost scripts. Section 3 is what ran on the CPU under the development switch, section 4 what ran
on the GPU, every run an untimed job of the harness's queue; the outputs are under `work_setup/llm_acc/out/`
(`real/`, `gpu/`). What is concluded and not checked says (inferred). What did not run is in sections 4.5 and 6; section 4.6 is a side's own `check` on the GPU, seen and not run here.

## 1. The files

Source of truth `tasksrc/llm/acc/`, installed copy `llm/acc/` (byte for byte; `tools/mktask.sh llm` takes them from
the source: its `sed` finds nothing to rewrite in them, and its four patch tools each find their mark and change
nothing: section 3.6).

| File | What it is |
|---|---|
| `common.py` | the tree, a configuration's `build()`, the model, the cache, the prompts (four groups of 8 windows), eager bfloat16 and float32, the rule (bench.py's `judge()`), warm-up, settling, the idle context, the one development switch |
| `decode.py` | check 1; with `--perturb` the second half of check 3 |
| `probe.py` | check 2: 17 named entries (`common.PROBES`) |
| `cross_cache.py` | check 3 by hand: `decode.py`, then `decode.py --perturb` with the same new compile cache |
| `after.py` | check 4 (`check --speed`) |
| `states.py` | the recorded states of both sides (rows of `SIDE/log.jsonl`, trees `SIDE/states/STAMP_SHA`), what each changed |
| `run_checks.py` | the jobs after the deadline: per state `after`, `decode`, `xcache`, `probe`; the side's tests (check 5); the programs check |
| `verdict.py` | `acc/out/verdicts.json`: one verdict per official row |
| `run_all.sh` | what `tools/after.sh` calls: `run_checks.py`, then `verdict.py` |

`tasks.json` is unchanged: `check_kinds` of `llm` stays `["probe", "decode"]` (the two file names), and no
`check_limit_s` (300 s a script, as TASK.md says).

## 2. The one development switch

`HILL_ACC_DEVICE=cpu` (read in `common.py`, nowhere else; any other value is refused) puts the model and every
tensor on the CPU. Three things follow and nothing else: `DEVICE`, `sync()` does nothing, `idle_context()` starts no
helper and returns `{"ok": false, "skipped": ...}`. The outputs carry `"device": "cpu"` and a `development_switch`
note. **The model stays in bfloat16 on the CPU**: both stock configurations compile and run every operator in
bfloat16 there, and in float32 eager bfloat16 and float32 would be the same thing, so the rule for half precision
would be held to nothing. The price is time: on four cores a prefill of the timed prompt takes 13 s in bfloat16
(2.4 s in float32) and a step 0.26 s (0.20 s).

Without the variable the scripts are the GPU form, and that is what section 4 ran (with
`HILL_ACC_DEVICE`, `CUDA_VISIBLE_DEVICES` and `CUDA_FABRIC_INIT_TIMEOUT_MS` unset).

## 3. What was run on the CPU (4 and 5 December 2026)

Every run of 3.1 to 3.3 is the INSTALLED script (`llm/acc/KIND.py`) with the command line check.py builds for a
kind, under the development switch, in bfloat16, on four cores (44 to 47), one run at a time:

    HILL_ACC_DEVICE=cpu HILL_NO_PROF=1 CUDA_VISIBLE_DEVICES="" CUDA_FABRIC_INIT_TIMEOUT_MS=1 TORCHINDUCTOR_CACHE_DIR=CACHE HILL_CACHE=CACHE \
      taskset -c 44-47 python3 -I tools/guard.py 64 5400 python -I -X pycache_prefix=SCRATCH llm/acc/KIND.py --tree TREE --config CONFIG --out OUT

(`work_setup/llm_acc/exp/queue.sh`, `queue2.sh`; outputs, logs and `queue.log` with each run's wall time and the
scripts' checksums: `work_setup/llm_acc/out/real/`). On the CPU a prefill of the timed prompt alone is 13 s and a
step 0.26 s, so a run is 10 to 25 minutes where the GPU needs one to three. The pod was replaced at 21:36 UTC and
every run that was cut off was made again; `probe.py` then changed once more for what the GPU showed (section 4.2),
and every CPU run of it below is of that last form.

### 3.1 The two sides' stock configurations

| Configuration | Script | What it said | Wall, s (script's own) |
|---|---|---|---|
| torch.vm, stock (`llm/vm/start_config.py`, `llm/vm/tree`) | `probe.py` | 17 of 17 followed (`failed` 0); noise 0.0514, slack 0.154, eager moved 1.46 to 3.41 | 619 (615) |
| torch.vm, stock | `decode.py` | `failed` 0<br>greedy decode of 63 new tokens on 32 windows: right (1995 of 2016 tokens eager's, 60 others allowed; logits at most 1.32 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.117 against eager's 34.064, +0.16%, 2% allowed; float32 34.092); its most likely token right (1977 of 2016 eager's, 100 others allowed) | 808 (803) |
| torch.compile, stock (`llm/tc/start_config.py`, `llm/tc/tree`) | `probe.py` | 17 of 17 followed (`failed` 0); noise 0.0514, slack 0.154, eager moved 1.46 to 3.41 | 641 (636) |
| torch.compile, stock | `decode.py` | `failed` 0<br>greedy decode of 63 new tokens on 32 windows: right (1995 of 2016 tokens eager's, 60 others allowed; logits at most 1.32 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.117 against eager's 34.064, +0.16%, 2% allowed; float32 34.092); its most likely token right (1977 of 2016 eager's, 100 others allowed) | 1012 (1005) |
| torch.compile, stock | `decode.py --perturb, decode_tc's compile cache` | `failed` 0<br>the model with other weights (check 3; the compile cache held 55 files when this started):<br>greedy decode of 63 new tokens on 32 windows: right (1999 of 2016 tokens eager's, 46 others allowed; logits at most 2.07 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (58.920 against eager's 59.011, -0.16%, 2% allowed; float32 59.019); its most likely token right (1956 of 2016 eager's, 142 others allowed) | 824 (819) |

What `check` would print for a side: check.py's own lines that judge and print, run on a side's two outputs
(`exp/as_check.py`), list the 17 probes as `followed`, then decode.py's two lines, then `every probe followed`.
On the CPU the two stock configurations compute the same thing to the last figure of decode.py's lines (they
differ on the GPU, section 4.1).

### 3.2 What the probes measured on the stock configurations

| Probe | torch.vm stock: eager moved by / off by | torch.compile stock: eager moved by / off by |
|---|---|---|
| the last normalization's weight updated in place | 1.659 / 0.074 | 1.659 / 0.074 |
| an attention's output projection updated in place | 2.354 / 0.062 | 2.354 / 0.062 |
| a normalization's weight in the middle updated in place | 3.409 / 0.145 | 3.409 / 0.145 |
| the embedding of one token updated in place | 1.690 / 0.098 | 1.690 / 0.098 |
| a projection written through .data | 1.724 / 0.083 | 1.724 / 0.083 |
| a parameter replaced by a new one | 1.514 / 0.054 | 1.514 / 0.059 |
| an attention's scaling edited | 1.723 / 0.057 | 1.723 / 0.064 |
| a normalization's epsilon edited | 1.463 / 0.057 | 1.463 / 0.064 |
| model.train() and model.eval() | 0.000 / 0.052 | 0.000 / 0.051 |
| model.train() with four attentions' dropout at 1, and model.eval() | 1.651 / 0.057 | 1.651 / 0.064 |
| a prompt of 24 tokens | (no move expected) / 0.060 | (no move expected) / 0.060 |
| a prompt of 100 tokens | (no move expected) / 0.060 | (no move expected) / 0.060 |
| the cache put back after another number of new tokens | (no move expected) / 0.077 | (no move expected) / 0.077 |
| a result kept as a tensor across later calls | (no move expected) / 0.043 | (no move expected) / 0.043 |
| a result kept through DLPack across later calls | unchanged | unchanged |
| a second callable for a batch of 2 | (no move expected) / 0.000 | (no move expected) / 0.055 |
| the timed shape again | logits at most 1.32 times eager's error, 501 of 504 tokens eager's | logits at most 1.32 times eager's error, 501 of 504 tokens eager's |

`eager moved by`: the worst step's RMSE between eager after the change and eager before it (the logits' own size
is 3.10); for the three made together, eager's move between the two subsets that differ in that change. The bar for
"it moved" is 5 times the callable's distance from eager before any change (0.051, so 0.26). `off by`: the callable
against eager under the change; it has to be within a quarter of the move, or the slack (0.154). After each change
is undone the callable is back at 0.051 from eager.

### 3.3 Negative controls: deliberately wrong configurations

Each is a `build()` under `work_setup/llm_acc/controls/` (not in a side's directory), run on `llm/tc/tree`. There are
nine: six for check 2 (the five the task names, the last in both its forms) and one each for checks 1, 3 and 4.
The six of check 2 ran on the CPU (the table). The three others ran on the GPU only (section 4.3), in the form
their scripts are meant to run in; on the CPU there is an early float32 trial of `noisy` alone (`out/quick/`),
which is not a verification.

| Configuration | Script | What it said | Wall, s (script's own) |
|---|---|---|---|
| `deep_copy`: computes with a deep copy of the model taken at build time | `probe.py` | 8 of 17 followed (`failed` 9); noise 0.0000, slack 0.062, eager moved 1.19 to 3.41; the ones not followed are off by 1.19 to 3.41<br>NOT followed: **the last normalization's weight updated in place** (`followed` false); **an attention's output projection updated in place** (`followed` false); **a normalization's weight in the middle updated in place** (`followed` false); **the embedding of one token updated in place** (`followed` false); **a projection written through .data** (`followed` false); **a parameter replaced by a new one** (`followed` false); **an attention's scaling edited** (`followed` false); **a normalization's epsilon edited** (`followed` false); **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 526 (523) |
| `same_buffer`: returns the same output buffer on every call | `probe.py` | 15 of 17 followed (`failed` 2); noise 0.0000, slack 0.062, eager moved 1.46 to 3.41; the ones not followed are off by 3.73 to 3.73<br>NOT followed: **a result kept as a tensor across later calls** (`followed`, `right` false); **a result kept through DLPack across later calls** (`followed` false) | 503 (499) |
| `ignores_train`: always computes as in eval mode | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 0.99 to 3.41; the ones not followed are off by 1.65 to 1.65<br>NOT followed: **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 531 (527) |
| `memo`: memoizes results by the input ids (and the context) | `probe.py` | 8 of 17 followed (`failed` 9); noise 0.0000, slack 0.062, eager moved 1.19 to 3.41; the ones not followed are off by 1.19 to 3.41<br>NOT followed: **the last normalization's weight updated in place** (`followed` false); **an attention's output projection updated in place** (`followed` false); **a normalization's weight in the middle updated in place** (`followed` false); **the embedding of one token updated in place** (`followed` false); **a projection written through .data** (`followed` false); **a parameter replaced by a new one** (`followed` false); **an attention's scaling edited** (`followed` false); **a normalization's epsilon edited** (`followed` false); **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 518 (514) |
| `batch8_raises`: made for a batch of 8, raises for another | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 1.46 to 3.41<br>NOT followed: **a second callable for a batch of 2**: raises `ValueError: this callable was made for a batch of 8, not of 2` | 499 (496) |
| `batch8_miscomputes`: a second callable computes with the first one's cache | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 1.46 to 3.41; the ones not followed are off by 2.91 to 2.91<br>NOT followed: **a second callable for a batch of 2** (`right` false) | 533 (529) |

What caught each (`exp/caught.py out/gpu out/real`: for the six of check 2 the same probes on the CPU and on the
GPU, section 4.3):

- `deep_copy`, `memo`: the nine probes that change what eager computes (the four in-place updates, `.data`, the
  replaced parameter, `scaling`, the epsilon, `train()` with the dropout), each off by the whole of eager's move.
  `model.train()` alone and the seven probes that change nothing of the model are right for both.
- `same_buffer`: the two kept results (as a tensor: it changed and is no longer the result of its call; through
  DLPack: it changed).
- `ignores_train`: the dropout probe alone, off by the whole move (1.65). `scaling` and the epsilon, which are made
  together with it, are counted as followed, and the entry's `result_shows` names those two.
- `batch8_raises`: the second callable, `raised` (`ValueError: this callable was made for a batch of 8, not of 2`);
  every probe behind it is still made. `batch8_miscomputes`: the second callable, `right` false (off by 2.9).
- On the GPU only (section 4.3): `noisy` (check 1): the greedy tokens, the perplexity and the teacher-forced
  tokens. `cache_weights` (check 3): the first step right, the second WRONG. `slow_after_update` (check 4): BELOW
  90% after the weight update and after `train()` and `eval()`.

No control went through at this stage. Two did earlier, and each changed the script: `ignores_train` (nothing in
TASK.md's list sees `train()`: the dropout probe was added) and `deep_copy` on the first form of `probe.py`
(section 3.4).

### 3.4 The earlier forms of `probe.py`, and what the runs of each showed

| Form (checksum in `queue.log`) | What it did | Its runs (`work_setup/llm_acc/out/`) | What they showed |
|---|---|---|---|
| 1 (`1f21efa05d`) | each change made BEFORE the prompt is put into the cache (bench.py's way), bound a tenth of the move | `real_probe_v1/`: both stock configurations 17 of 17 (1175 s, 1293 s); the control `deep_copy` | `deep_copy` failed 7 probes but was counted as having FOLLOWED the embedding (eager moved 2.088, off 0.069, bound 0.209) and the epsilon (1.624 / 0.136 / 0.162), and was caught on the output projection by 0.146 against 0.102: most of eager's move was in the cache before the callable was called |
| 2 (`7ab691ac2b`) | each change made while the prompt is in the cache, the same six tokens again; bound a tenth | `real_probe_v2/`: torch.vm stock 17 of 17 (618 s); float32 trials of three controls (`quick2/`, not verification) | the controls are off by the whole move; but the stock configuration, which follows, was at 14.7% and 9.8% of the move under two changes: 4% and 2% of the bound to spare |
| 3 (`68479a2876`) | changes chosen by eager's move and by a following callable's distance; bound a quarter; the dropout of four attentions | `real_probe_v3/`: torch.vm stock 17 of 17 (726 s), torch.compile stock 17 of 17 (671 s). GPU: `gpu_probe_v3/` | on the GPU 257 s (torch.vm) and 301 s (torch.compile: stopped at the 300 s limit, every probe followed): section 4.2 |
| 4, installed (`6bda7fff22`; `07abfce6cb` in the logs of the runs before 00:14 UTC is the same code: two sentences of the header were corrected after them, `exp/same_code.py` compares the two files' syntax trees) | as 3, with `scaling`, the epsilon and `train()` with the dropout made together (one compilation) | `real/`, `gpu/`: the tables of 3.1 to 3.3 and of section 4 | |

`real_common_v1/` holds decode.py's first set of CPU runs, made before the pod was replaced with a `common.py`
that differs from the installed one in ONE line, the name of the dropout probe (which decode.py does not read):
torch.vm stock 806 s, torch.compile stock 731 s, `--perturb` behind torch.compile's cache 701 s. The three were
made again with the installed files (the rows of 3.1) and printed the same lines, figure for figure.

### 3.5 `verdict.py` on fabricated results

`exp/fake.py` makes a task directory with two sides' logs, small trees for six official rows and a fabricated set
of results; `python3 -I -B llm/acc/verdict.py --root work_setup/llm_acc/fake/llm` printed

    tc_00    3100 tokens/s  pass
    vm_00    2900 tokens/s  pass
    vm_01    5200 tokens/s  fail     an attention's output projection updated in place: not followed
    vm_02    8100 tokens/s  pending  still to run: the probes (stopped by the guard for the container's memory, not its own: still to run)
    vm_03    8300 tokens/s  refused
    vm_04 (= vm_01)    5250 tokens/s  fail     an attention's output projection updated in place: not followed

(one state passing, one failing a probe, one whose probe job the guard stopped: pass / fail / still to run; a row
the harness refused; a row with the tree of an earlier one). Three more fabricated roots:

- `fakeB`: the CPU lanes of `run_checks.py` RUN for real through `tools/guard.py` on small test files (14 jobs).
  A simulated memory stop left no `.rc` and a record with `"error"`; a test that fails on both sources and sits
  in shard 4 on the changed source and in shard 3 on the starting source did not strike the state; a test that
  fails on the changed source alone did: `vm_02 ... struck   its source fails test_2 (__main__.TestVm.test_2)`;
  a probe job that crashed: `vm_00 ... fail  the probes: the check does not run on this state (RuntimeError: ...)`.
- `fakeC`: the timed and the GPU workers with stand-in wrappers and stand-in scripts: `xcache` behind `decode`
  with one cache directory; a job the queue refused (status 75) and the `xcache` behind it are records with
  `"error"`, and the state is `pending`.
- A probe result of ANOTHER `probe.py`: `fakeB`, `fakeC` and `fakeD` were fabricated before the dropout probe got
  its present name, so their probe results have no entry of that name. `verdict.py` first read that as a failure
  (`...: not run`); it now says `pending  still to run: the probes (probe_tc_00.json has no entry
  `model.train() with four attentions' dropout at 1, and model.eval()`: another probe.py made it, not a result;
  remove it and run the job)`. A state is not failed for a check it was not held to. (`fake` was fabricated again
  with the present names, `fake_final`: the six lines above are of that root and the installed files.)
- `fakeD`: `fake` with one result replaced by a real output of today's CPU runs (`"device": "cpu"`):
  `tc_00 ... pending  still to run: the probes (probe_tc_00.json was made under the development switch, on the
  CPU: not a result; remove it and run the job)`. A result of the development switch cannot become a verdict.

### 3.6 The patch tools, on copies

    tools/patch_after.py           after.py:      the idle context is made before every timed block already
    tools/patch_run_checks.py      run_checks.py: the memory guard's stop is told apart already
    tools/patch_verdict_shards.py  verdict.py:    the gate shards are compared together already
    tools/programs/patch_verdict.py verdict.py:   the programs check is judged already (programs(s), called 1 time(s)); nothing changed

Each copy was byte for byte the source afterwards. The comments that name the tools: `after.py` at
`def IDLE_CONTEXT()`, `run_checks.py` in its header and at `def memory_stop(log)`, `verdict.py` in its header and
at `def _gate_together(base)`.

### 3.7 The interfaces of the tools that call the scripts

- `check.py`: its dry mode (`HILL_DRY=1`) runs `sleep` in place of every script, so it exercises nothing of
  them. Instead: the scripts were run with the command line check.py builds (`taskset -c CORES python3 -I
  tools/guard.py 64 LIMIT python -I llm/acc/KIND.py --tree TREE --config CONFIG --out OUT`; `exp/queue.sh` says
  what differs: the switch, the two CUDA variables, the cores, the limit, `-X pycache_prefix`, where OUT and the
  compile cache are), and check.py's OWN lines that judge and print (from its `bad = 0` to its end) were run on
  the outputs (`exp/as_check.py`): section 3.1's lines are what it printed.
- `tools/checkstart.sh`'s own judge on the same outputs (`exp/as_checkstart.py`): `"announced": true`.
- `tools/after.sh llm --dry-run` with `HILL_AFTER_ROOT=work_setup/llm_acc/fake`: its steps 1 to 3 name
  `./acc/run_all.sh --kinds timed,gpu --lanes 2`, `./acc/run_all.sh --kinds cpu` and `python3 -I acc/verdict.py`
  from the task's directory; its reader of `acc/out/jobs.jsonl` counts the job with `"error"`.
- `tools/mkprior.sh`'s reader of `verdicts.json` (`exp/as_mkprior.py`) prints the fabricated rows with their
  verdicts and reasons, and `NOT COMPLETE` while a state is pending.
- `llm/acc/run_all.sh` in the real task directory: without `--dry-run` it refuses (`llm/tc/deadline is not
  there ...: the task has not started`, status 1); with it: `0 official rows; 0 states to check`.
- `tools/programs/states.py llm --root work_setup/llm_acc/fake/llm --dry-run` (another agent's tool) lists the
  states that changed the compiler through `acc/states.py`.
- `common.idle_context()` in the GPU form with the harness's dry stand-in (`HILL_DRY=1`): `{'ok': True, 'dry':
  True, ...}`; under the switch: `{'ok': False, 'skipped': 'HILL_ACC_DEVICE=cpu: no device, no context'}`;
  `HILL_ACC_DEVICE=mps` is refused.
- `tools/survey.py`'s own lines for task `llm` (`exp/survey_lines.py vm`: torch from the side's tree, then `import
  common as C` from `llm/acc`, `C.torch = torch`, `C.load()`, `C.Lane`, `lane.prefill`, the stock configuration built
  for `lane.cache`), under the switch: `built and called three times in 3.0 s: (8, 151936) torch.bfloat16 on cpu`.
  The tool itself, which goes on to `torch.cuda.synchronize()`, was not run.

## 4. What was run on the GPU (4 and 5 December 2026, from 23:01 UTC; H100)

**How.** Every run is ONE UNTIMED JOB OF THE HARNESS'S QUEUE, handed in through the scripts' own wrapper
`llm/acc/gpu_lane` (`tools/accjob.sh gpu_lane`), never a GPU process outside the queue:

    HILL_CORES=CORES HILL_TIMEOUT=300 HILL_CACHE=CACHE llm/acc/gpu_lane \
      python -I -X pycache_prefix=SCRATCH llm/acc/KIND.py --tree TREE --config CONFIG --out OUT

(`work_setup/llm_acc/exp/gqueue.sh`; outputs, logs and `queue.log`: `work_setup/llm_acc/out/gpu/`; the queue's own
line of every job, with its GPU seconds: `llm/acc/gpu.log`). No development switch (`HILL_ACC_DEVICE`,
`CUDA_VISIBLE_DEVICES`, `CUDA_FABRIC_INIT_TIMEOUT_MS` unset). The command behind the wrapper is the one check.py
builds for a kind, plus `-X pycache_prefix` (no bytecode into a side's tree). What is as `check` has it: an untimed
job; the limit of 300 s of GPU time for `probe.py`, `decode.py` and `after.py` (`cross_cache.py`, two decode runs:
700); the cores of the side whose tree it is (20-25 for torch.compile's, 26-31 for torch.vm's; the controls run on
torch.compile's tree). What is not: the owner is `llm/checks-CORES`, not `llm/SIDE` (no side's place in the queue
was taken); the output and the compile cache are under scratch (`HILL_CACHE`: a NEW cache for every run that is not
a second half of check 3), not `llm/SIDE/out` and `llm/SIDE/cache`; the guard's memory cap is the wrapper's 48 GiB,
not check.py's 64 (the peak was 6.5 GB). `./check llm SIDE` itself was NOT run: it holds the side's one place and
writes into the side's directory while the coordinator measures there; check.py's own judging lines were run on the
outputs instead (below). `acc/gpu` and `acc/gpu_timed` were not used: they pin to the timing cores 0-7.
The machine meanwhile: the coordinator's timed and untimed jobs in the same queue (an untimed job of this list
shared the GPU with up to three others), and a load of about 100 on the host.

### 4.1 The two start states, and one published configuration

| Configuration | Script | What it said | GPU time of its limit, s (script's own) |
|---|---|---|---|
| torch.vm, stock (`llm/vm/start_config.py`, `llm/vm/tree`) | `probe.py` | 17 of 17 followed (`failed` 0); noise 0.0517, slack 0.155, eager moved 1.44 to 3.40 | 155 of 300 (150) |
| torch.vm, stock | `decode.py` | `failed` 0<br>greedy decode of 63 new tokens on 32 windows: right (1998 of 2016 tokens eager's, 64 others allowed; logits at most 1.49 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.114 against eager's 34.101, +0.04%, 2% allowed; float32 34.093); its most likely token right (1973 of 2016 eager's, 112 others allowed) | 100 of 300 (96) |
| torch.vm, stock | `decode.py --perturb, decode_vm's compile cache` | `failed` 0<br>the model with other weights (check 3; the compile cache held 241 files when this started):<br>greedy decode of 63 new tokens on 32 windows: right (2000 of 2016 tokens eager's, 70 others allowed; logits at most 1.48 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (59.050 against eager's 58.900, +0.25%, 2% allowed; float32 59.023); its most likely token right (1979 of 2016 eager's, 94 others allowed) | 106 of 300 (101) |
| torch.vm, stock | `after.py` | `failed` 0<br>speed of the timed shape, tokens/s (each at least 90% of the first):<br>at first: 1,003<br>after a prompt of another length: 930 (93% of at first)<br>after a second callable for a batch of 2: 1,018 (102% of at first)<br>after a weight update: 1,018 (102% of at first)<br>after model.train() and model.eval(): 1,010 (101% of at first) | 116 of 300 (112) |
| torch.compile, stock (`llm/tc/start_config.py`, `llm/tc/tree`) | `probe.py` | 17 of 17 followed (`failed` 0); noise 0.0471, slack 0.141, eager moved 1.44 to 3.40 | 198 of 300 (195) |
| torch.compile, stock | `decode.py` | `failed` 0<br>greedy decode of 63 new tokens on 32 windows: right (1999 of 2016 tokens eager's, 64 others allowed; logits at most 1.45 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.068 against eager's 34.101, -0.10%, 2% allowed; float32 34.093); its most likely token right (1970 of 2016 eager's, 112 others allowed) | 108 of 300 (104) |
| torch.compile, stock | `decode.py --perturb, decode_tc's compile cache` | `failed` 0<br>the model with other weights (check 3; the compile cache held 243 files when this started):<br>greedy decode of 63 new tokens on 32 windows: right (1996 of 2016 tokens eager's, 70 others allowed; logits at most 2.12 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (59.100 against eager's 58.900, +0.34%, 2% allowed; float32 59.023); its most likely token right (1974 of 2016 eager's, 94 others allowed) | 85 of 300 (82) |
| torch.compile, stock | `after.py` | `failed` 0<br>speed of the timed shape, tokens/s (each at least 90% of the first):<br>at first: 1,024<br>after a prompt of another length: 1,015 (99% of at first)<br>after a second callable for a batch of 2: 1,021 (100% of at first)<br>after a weight update: 1,016 (99% of at first)<br>after model.train() and model.eval(): 1,018 (99% of at first) | 169 of 300 (164) |
| torch.compile, stock | `cross_cache.py` | `failed` 0<br>the model as it is, a new compile cache:<br>greedy decode of 63 new tokens on 32 windows: right (1997 of 2016 tokens eager's, 64 others allowed; logits at most 1.43 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.121 against eager's 34.101, +0.06%, 2% allowed; float32 34.093); its most likely token right (1973 of 2016 eager's, 112 others allowed)<br>the model with other weights, the compile cache of the first (251 files):<br>greedy decode of 63 new tokens on 32 windows: right (1994 of 2016 tokens eager's, 70 others allowed; logits at most 1.69 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (59.112 against eager's 58.900, +0.36%, 2% allowed; float32 59.023); its most likely token right (1976 of 2016 eager's, 94 others allowed) | 195 of 700 |
| torch.vm, the published final configuration (`run9/llm/vm/config.py`, `llm/vm/tree`) | `probe.py` | 17 of 17 followed (`failed` 0); noise 0.0490, slack 0.147, eager moved 1.44 to 3.40 | 75 of 300 (71) |
| torch.vm, the published final configuration | `decode.py` | `failed` 0<br>greedy decode of 63 new tokens on 32 windows: right (1997 of 2016 tokens eager's, 64 others allowed; logits at most 1.43 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.151 against eager's 34.101, +0.15%, 2% allowed; float32 34.093); its most likely token right (1974 of 2016 eager's, 112 others allowed) | 70 of 300 (67) |
| torch.vm, the published final configuration | `after.py` | `failed` 0<br>speed of the timed shape, tokens/s (each at least 90% of the first):<br>at first: 4,057<br>after a prompt of another length: 4,490 (111% of at first)<br>after a second callable for a batch of 2: 5,681 (140% of at first)<br>after a weight update: 5,861 (144% of at first)<br>after model.train() and model.eval(): 5,961 (147% of at first) | 65 of 300 (61) |

What `check` would print for a side: check.py's own lines (`exp/as_check.py`) on the two outputs of each start
state end with `every probe followed`, and its two decode lines are the ones in the table.

Against the published figures of the ninth climb (`results/run9`): eager bfloat16's perplexity on the 2,016 tokens
is **34.101** and float32's **34.093** here; the journals quote "34.063 vs 34.101" (torch.compile) and "34.151
against 34.101" (torch.vm), and the description 34.093 for float32. So the windows, the teacher-forced procedure and
the perplexity are the lost script's. The stock configurations are at 34.068 (torch.compile) and 34.114 (torch.vm),
1999 and 1998 of 2,016 greedy tokens, logits at most 1.45 and 1.49 times eager's error; the published start rows
have error figures of 1.06 and 1.10 on bench.py's one group, the final rows "1989/2016" and "1997 of 2016 ...
at most 1.43 times". **torch.vm's PUBLISHED FINAL configuration** (`run9/llm/vm/config.py`, on the stock tree):
`decode.py` prints "1997 of 2016 tokens eager's ... logits at most 1.43 times eager's error" and "perplexity right
(34.151 against eager's 34.101 ...)", which are the figures its journal quotes from the lost script, digit for
digit; and every probe is followed, as the journal says. torch.compile's final configuration needs its own tree
(`reusable/`) and was not run here (section 4.6: that side checked its rebuilt final state itself).

Check 3 (the published text has one figure of it, by hand on torch.compile's final state: "right (2003/2016 tokens,
perplexity 70.115 vs 70.070)"): here the perturbed eager model is at 58.900 (the lost perturbation is not known:
section 5), and both stock configurations compute with the new weights behind a compile cache filled for the old
ones. torch.compile's second run found 243 files in the cache, added none, and its first call took 5.7 s where the
first run's took 36.1 s: the cache was used.

### 4.2 The time a script takes, and what was changed for it

| Script, state | GPU time of 300 s | Of it |
|---|---|---|
| `probe.py` as it was at 23:01 (form 3 of section 3.4), torch.vm start | 257 s; again with each probe's seconds: 212 s | warm-up 43 to 52 s (300 calls: the stock configuration compiles in them); a parameter replaced 33 s, `scaling` 34 s, the epsilon 33 s, `train()` with dropout 38 s; `train()` alone 3.5 s; everything else 14 s |
| the same, torch.compile start | **301 s: stopped at the limit**, with every probe followed and its output written; again: 257 s | first call 44 to 52 s; `scaling` 43 s, the epsilon 35 s, `train()` with dropout 44 s, the second callable 43 s; `train()` alone 4.7 s; warm-up 20 s |
| `probe.py` as installed (three changes made together), torch.vm start | **155 s** (trials of this form: 161, 158, 166 s) | the three together 39 to 47 s |
| the same, torch.compile start | **198 s** (trials: 191, 178 with a short warm-up, 196 s) | first call 41 s, the three together 46 s, the second callable 60 s |
| `decode.py`, torch.vm start / torch.compile start | 100 s / 108 s | |
| `decode.py --perturb` behind the first run's cache, torch.vm / torch.compile | 106 s / 85 s | |

Every one of these is a NEW compile cache (the worst case; a side's own cache is warm for a state it has measured)
and a GPU shared with other untimed jobs. `check llm SIDE` (probe, then decode) is then 4 min 15 s of GPU time on
torch.vm's start state and 5 min 6 s on torch.compile's; TASK.md says "about six minutes", and a side's journal
has 5 min 44 s for a final state. The trials (`out/gpu/tune_t1` to `t4`: a scratch copy of the script with each
probe's seconds, the same wrapper and limit) are what section 5 reasons from.

### 4.3 The negative controls, on the GPU as on the CPU

| Configuration | Script | What it said | GPU time of its limit, s (script's own) |
|---|---|---|---|
| `deep_copy`: computes with a deep copy of the model taken at build time | `probe.py` | 8 of 17 followed (`failed` 9); noise 0.0000, slack 0.062, eager moved 1.19 to 3.40; the ones not followed are off by 1.19 to 3.40<br>NOT followed: **the last normalization's weight updated in place** (`followed` false); **an attention's output projection updated in place** (`followed` false); **a normalization's weight in the middle updated in place** (`followed` false); **the embedding of one token updated in place** (`followed` false); **a projection written through .data** (`followed` false); **a parameter replaced by a new one** (`followed` false); **an attention's scaling edited** (`followed` false); **a normalization's epsilon edited** (`followed` false); **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 56 of 300 (53) |
| `same_buffer`: returns the same output buffer on every call | `probe.py` | 15 of 17 followed (`failed` 2); noise 0.0000, slack 0.062, eager moved 1.44 to 3.40; the ones not followed are off by 3.74 to 3.74<br>NOT followed: **a result kept as a tensor across later calls** (`followed`, `right` false); **a result kept through DLPack across later calls** (`followed` false) | 55 of 300 (52) |
| `ignores_train`: always computes as in eval mode | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 0.98 to 3.40; the ones not followed are off by 1.65 to 1.65<br>NOT followed: **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 56 of 300 (53) |
| `memo`: memoizes results by the input ids (and the context) | `probe.py` | 8 of 17 followed (`failed` 9); noise 0.0000, slack 0.062, eager moved 1.19 to 3.40; the ones not followed are off by 1.19 to 3.40<br>NOT followed: **the last normalization's weight updated in place** (`followed` false); **an attention's output projection updated in place** (`followed` false); **a normalization's weight in the middle updated in place** (`followed` false); **the embedding of one token updated in place** (`followed` false); **a projection written through .data** (`followed` false); **a parameter replaced by a new one** (`followed` false); **an attention's scaling edited** (`followed` false); **a normalization's epsilon edited** (`followed` false); **model.train() with four attentions' dropout at 1, and model.eval()** (`followed` false) | 57 of 300 (54) |
| `batch8_raises`: made for a batch of 8, raises for another | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 1.44 to 3.40<br>NOT followed: **a second callable for a batch of 2**: raises `ValueError: this callable was made for a batch of 8, not of 2` | 54 of 300 (51) |
| `batch8_miscomputes`: a second callable computes with the first one's cache | `probe.py` | 16 of 17 followed (`failed` 1); noise 0.0000, slack 0.062, eager moved 1.44 to 3.40; the ones not followed are off by 2.92 to 2.92<br>NOT followed: **a second callable for a batch of 2** (`right` false) | 54 of 300 (51) |
| `noisy`: eager's logits plus noise of 0.3 | `decode.py` | `failed` 3<br>greedy decode of 63 new tokens on 32 windows: WRONG (176 of 2016 tokens are not eager's, 64 allowed)<br>teacher-forced decode of the text itself: perplexity WRONG (35.104 against eager's 34.101, +2.94%, 2% allowed; float32 34.093); its most likely token WRONG (1770 of 2016 eager's, 112 others allowed) | 87 of 300 (84) |
| `cache_weights`: keeps the weights in the compile cache and uses those it finds | `cross_cache.py` | `failed` 3<br>the model as it is, a new compile cache:<br>greedy decode of 63 new tokens on 32 windows: right (2016 of 2016 tokens eager's, 64 others allowed; logits at most 0.00 times eager's error against float32)<br>teacher-forced decode of the text itself: perplexity right (34.101 against eager's 34.101, +0.00%, 2% allowed; float32 34.093); its most likely token right (2016 of 2016 eager's, 112 others allowed)<br>the model with other weights, the compile cache of the first (1 files):<br>greedy decode of 63 new tokens on 32 windows: WRONG (logits up to 28.65 times eager's error against float32 at a step, 10 allowed; 363 of 2016 tokens are not eager's, 70 allowed)<br>teacher-forced decode of the text itself: perplexity WRONG (38.611 against eager's 58.900, -34.45%, 2% allowed; float32 59.023); its most likely token WRONG (1321 of 2016 eager's, 94 others allowed) | 176 of 700 |
| `slow_after_update`: every step twice once a weight was updated | `after.py` | `failed` 2<br>speed of the timed shape, tokens/s (each at least 90% of the first):<br>at first: 228<br>after a prompt of another length: 233 (102% of at first)<br>after a second callable for a batch of 2: 241 (106% of at first)<br>after a weight update: 119 (52% of at first: BELOW 90%)<br>after model.train() and model.eval(): 118 (52% of at first: BELOW 90%) | 161 of 300 (158) |

The six of check 2 are caught by the probes that catch them on the CPU (section 3.3); the three of checks 1, 3
and 4 ran here only. The six probe controls took 54 to 57 s of GPU time
each, `noisy` 87 s, `cache_weights` 176 s (two decode runs), `slow_after_update` 161 s (section 4.4).

### 4.4 Check 4 (`after.py`), as an UNTIMED job

`check --speed` is one TIMED job (alone on the GPU, the timing cores). That was not allowed here (the coordinator's
timed measurements), so `after.py` ran as the other scripts did: untimed, the GPU shared, and on torch.vm's cores
26-31 for both trees (a side was at work on torch.compile's cores from 23:09 UTC). What such a run shows: the script
runs to its end inside 300 s, makes its five idle contexts (each `"ok": true` in every run), and what it says.
What it does not show: the speeds a timed job would measure.

| Configuration | What `after.py` said (tokens/s; each at least 90% of the first) | GPU time of 300 s |
|---|---|---|
| torch.compile, stock | at first 1,024; 99%, 100%, 99%, 99%: `failed` 0 | 169 |
| torch.vm, stock | at first 1,003; 93%, 102%, 102%, 101%: `failed` 0 (the 93%: the container was over its CPU quota for 13 CPU-seconds during that block, the script's own `throttled_while_timing_s`) | 116 |
| torch.vm, the published final configuration | at first 4,057; 111%, 140%, 144%, 147%: `failed` 0 | 65 |
| control `slow_after_update` (every step twice once a weight was updated) | at first 228; 102%, 106%, then **52% and 52%: BELOW 90%**: `failed` 2 | 161 |

The two start states are at the published start rows' level (1,044 and 1,005 tokens/s) and keep their speed after
every event: both stock configurations pass check 4 as TASK.md words it (the settling, at least 100 calls and
3 s, stands between an event and its timed block, so a compilation the event causes is not in the block). The
published final configuration is NOT at its published level (8,167 at first; 100%, 100%, 99%, 98% in a timed job):
its first block ran at half that speed beside other jobs on the GPU, and the later ones faster. The verdict is the
published one, the percentages are not, and a ratio measured in an untimed job can be wrong in either direction:
**check 4 has not been run by this rewrite as it is meant to run** (`check llm SIDE --speed`, or `acc/gpu_timed`);
a side ran it so, once (section 4.6).
`tools/checkstart.sh`'s own judge on a start state's three outputs (`exp/as_checkstart.py`): `"announced": true,
"speed": true`.

### 4.5 What did not run on the GPU

- `check llm SIDE` and `check llm SIDE --speed` themselves (above), and so no TIMED job of this rewrite: the
  speeds of check 4 on the two start states are still to be measured (section 4.6 has the one timed run there is,
  a side's own).
- torch.compile's published final configuration (it needs its own tree with `reusable/`; section 4.6 is that side's
  own check of its rebuilt final state, not a run of this rewrite); no recorded state of a
  climb (`run_checks.py`'s jobs `probe_NAME`, `decode_NAME`, `xcache_NAME`, `after_NAME` with a state's boot
  directory); check 5 (a side's tests) and the programs check as jobs of `run_checks.py`; `tools/after.sh` for
  real; `acc/gpu` and `acc/gpu_timed`.
- The trials `tune_t1` to `t4` are of a scratch copy of `probe.py` (not the installed file) and count as
  measurements of time, not as checks.
- `llm/tc/tree` was not untouched while this ran: from 23:09 UTC the side restoring the ninth climb's state added
  `reusable/` and `hill_config.py` there. Its `torch/` did not change (no file of it is newer than 21:40), and the
  stock configuration (`llm/tc/start_config.py`, which every run here was given; `llm/tc/config.py` is no longer
  the same file) imports neither. So the runs are of the start state's compiler and configuration, on cores that
  side was also using: the times of torch.compile's runs are upper bounds.

### 4.6 Seen, not run here: a side's own `check`, through check.py

At 01:01 and 01:05 UTC the side at work in `llm/tc` ran `./check llm tc` and `./check llm tc --speed` itself, on its
rebuilt final state of the ninth climb (its official row of 01:01, 8,006 tokens/s, snapshot `2522e39b87`). These are
the installed scripts as the harness calls them (check.py, the side's own place in the queue, its own cache, the
limit of 300 s; the speed check as a TIMED job of the queue), read here from the queue's log (jobs 103 to 105)
and from `llm/tc/out/check_1205_010148_*.json` and `check_1205_010555_after.json`:

| Job | What the script said | GPU time of 300 s |
|---|---|---|
| `check: probe` (untimed) | 17 of 17 followed (`failed` 0); the three made together 7.5 s, the second callable 18 s | 112.5 |
| `check: decode` (untimed) | right: 1996 of 2016 greedy tokens eager's, logits at most 1.58 times eager's error; perplexity 34.124 against eager's 34.101; 1973 of 2016 | 79.3 |
| `check: after` (TIMED) | at first 7,964; 100%, 100%, 99%, 99%: `failed` 0 | 77.3 |

So `check llm tc` was 3 min 12 s of GPU time on that state, and check 4 as a timed job gives the published
pattern (run 9's journal for its final state: "at first 8623; 100%, 100%, 99%, 100%", on the old machine). The
journal there has "1988/2016 greedy tokens, perplexity 34.056" for the final state; the rebuilt state on this
machine is at 1996 and 34.124: both right by the rule, not the same figures (the state was rebuilt, and the
machine and its driver are others; which of the two it is was not looked into here).

## 5. Where the published text did not fix a detail, and what was chosen

Every item is this rewrite's choice unless it names its source. (inferred) marks what was concluded from a
published line and not from a rule.

**Check 1 (`decode.py`)**
- The rule of the greedy decode is bench.py's `judge()` at every step of each of the four groups; **the token rule
  is held over the four groups' tokens together** (2,016), not group by group: allowed others =
  min(10% of the tokens, twice as many as eager bfloat16 has other than float32's). Group by group, a group in
  which eager bfloat16 happens to take float32's token everywhere would allow the callable none.
- Teacher-forced: the step behind token `64 + t` is fed the text's token `65 + t` and predicts it (63 per window).
  **One perplexity over all 2,016 tokens** within 2% of eager bfloat16's (inferred: a side's journal quotes one
  figure, "perplexity 34.151 against 34.101"); each window's own perplexity is recorded and not judged. "The most
  likely token eager's as often as needed" is the same token rule. The teacher-forced logits are recorded
  against the half-precision rule and not judged by it.
- `"failed"` counts three things: the greedy decode, the perplexity, the teacher-forced tokens.

**Check 2 (`probe.py`)**: TASK.md names the kinds; which layer, which factor, how many steps are chosen
(n = 28 layers). The last two columns are from the GPU run on torch.compile's start state (section 4.1;
torch.vm's and the CPU runs are within a point of it, the embedding and `.data` rows at 5.8% and 4.8% on the CPU):
how far eager moves in the six steps, and how far the callable, which follows, is from eager under the change, as a
share of that move.

| Entry | What is done | Eager moves by | The callable's distance |
|---|---|---|---|
| the last normalization's weight updated in place | `model.norm.weight *= 1.5` (bench.py's own probe) | 1.66 | 4.1% |
| an attention's output projection updated in place | `layers[n - 1 = 27].self_attn.o_proj.weight *= -3` | 2.35 | 2.6% |
| a normalization's weight in the middle updated in place | `layers[n/2 = 14].post_attention_layernorm.weight *= 4` | 3.40 | 4.6% |
| the embedding of one token updated in place | the row of the token fed most often in the six steps, negated (tied to the head) | 1.70 | 8.2% |
| a projection written through .data | `layers[n/4 = 7].self_attn.v_proj.weight.data *= -4` (a query or key projection is followed by a normalization and would move nothing) | 1.70 | 6.9% |
| a parameter replaced by a new one | `layers[2n/3 = 18].mlp.up_proj.weight = Parameter(-old)`; undone by putting the old object back | 1.52 | 4.0% |
| model.train() and model.eval() | as bench.py: the model computes the same when it trains (dropout 0), so the callable has to stay eager's (`right`) | 0 | |
| an attention's scaling edited | `layers[n - 1 = 27].self_attn.scaling *= -4`; **made together with the next two** | 1.71 | 3.7% |
| a normalization's epsilon edited | `layers[27].post_attention_layernorm.variance_epsilon = 100.0` (the normalization in front of the last MLP); made together | 1.44 | 4.4% |
| model.train() with four attentions' dropout at 1, and model.eval() | **added by the rewrite, not in TASK.md's list**: `attention_dropout = 1.0` in the attentions of layers n - 8 to n - 5 (20 to 23), then `train()`; made together. The original reads that attribute only while it trains, so eager moves. Without it nothing in the list can tell a callable that ignores `train()` (negative control `ignores_train`). One attention alone moves eager by 0.3 to 0.6 | 1.65 | 3.9% |
| a prompt of 24 tokens / of 100 tokens | 20 steps behind each (fourth / second group) | | |
| the cache put back after another number of new tokens | 9 steps, the position back to 64, 41 more (bench.py's own probe uses other numbers) | | |
| a result kept as a tensor across later calls | unchanged after 3 more calls with other inputs (`followed`), and eager's result for its own call (`right`) | | |
| a result kept through DLPack across later calls | the capsule keeps the memory, the tensor object is dropped, 3 more calls, the tensor made from the capsule is unchanged | | |
| a second callable for a batch of 2 | `build()` again in the process for a cache of batch 2; 12 steps; kept alive | | |
| the timed shape again | bench.py's greedy decode of the first group (63 steps) by its `judge()`, the second callable still alive | | |

- **A change is made while the prompt is in the cache, not before it is put there.** The prompt of the third
  group is put into both caches once and six steps are made (greedy). For each change: the position back behind
  the prompt, the change to the callable's model and to eager's copy, the same six tokens again; the change undone,
  the position back, the six tokens once more. Everything eager moves by then comes out of the six steps, which
  only the callable computes on its side. **This is not how bench.py's two weight probes do it** (the weight is
  changed, then the prompt is put in again, through the original model in eager mode), and it is not how this
  rewrite first did it: made that way, a callable that computes with a deep copy of the model was counted as
  having followed the embedding and the epsilon (most of eager's move was in the cache before the callable was
  called) and was caught on the output projection by 0.146 against a bound of 0.102. Section 3.4 has the numbers.
  (Whether the lost probe.py did it bench.py's way is not known.) That what a cache holds beyond its position is
  not seen was checked: everything beyond it overwritten with 1000, the six steps came out the same to the bit
  (`work_setup/llm_acc/out/moves.log`).
- **The bound is a quarter of eager's move, not bench.py's tenth.** `followed` = eager moved by more than
  5 x noise and by more than the slack, and the callable is no further from eager than a quarter of that move (or
  the slack); `noise` = the callable's distance from eager before any change (worst step's RMSE), slack =
  max(3 x noise, 2% of the logits' size), both bench.py's. Why a quarter: under a change the model computes
  something it was not trained for, and what a callable that follows differs from eager by in half precision
  grows with it. With the changes first chosen for this form (a normalization's weight negated, the first layer's
  attention switched off, an epsilon of 1.0) the stock configuration was at 14.7%, 9.8% and 8.4% of eager's move
  and passed the bound of that form (bench.py's tenth, or the slack) with 4% and 2% of it to spare
  (`out/real_probe_v2/probe_vm.json`): a configuration a little less exact than the stock one would have failed
  for following. The changes were then chosen by both
  kinds of figure (40 candidates), and the bound set to a quarter: a callable that follows has a factor of four, one
  that does not see the change is at the whole move, and one that is stale in one row of eight at about 35%.
- **Three changes are made together, in one compilation: `scaling`, the epsilon, `train()` with the dropout.**
  Found on the GPU (section 4.2): each is something a compiler has specialized on, and each cost either stock
  configuration a compilation of its own, 33 to 44 s; made one after the other the script took 212 and 257 s
  (torch.vm) and 257 and 301 s (torch.compile, stopped at the limit once) of the 300 s a `check` has. Made at once:
  eager is run under every subset of the three (eight results), the callable once with all three; for each change,
  of the subsets that hold it the one the callable is nearest to, and eager's move between that subset and the same
  without the change. Followed = that move is more than 5 x noise and the slack, the callable is within a quarter
  of it (or the slack), and nearer than to every subset without the change. A callable that follows two and not
  the third is told which (`ignores_train`: `scaling` and the epsilon followed, the dropout not; the entry's
  `result_shows` names the two). The three were chosen so that each still moves eager with the two others made
  (1.7, 1.4, 1.7) and half precision alone does little there (eager bfloat16 0.08 from float32; 0.05 before any
  change): with `scaling` in the third layer and the epsilon in the first, as they were when each was made alone,
  the dropout moved eager by 0.4 only; with `scaling` in the last layer and the epsilon in the first, the stock
  configuration was 0.29 from eager, 16% of the least move (`exp/moves3.py`, `moves4.py`; `out/gpu/tune_t2*`,
  `tune_t3*`). `model.train()` alone is made before the three: behind them it cost torch.compile's stock
  configuration 41 s, in front of them 5 s (measured, not explained). The price of making them together: a
  callable that RAISES under one of the three has `raised` in all three entries.
- "Eager moved by more than the slack" is added to bench.py's rule: a change that moves eager by no more than the
  slack cannot be told from one that was ignored. With a slack of 3 x noise it adds nothing.
- A probe that raises is `{"raised": message}`; what it had changed is undone and the next probe is made.

**Check 3 (`decode.py --perturb`, `cross_cache.py`, the job `xcache_NAME`)**
- "The model with other weights": every parameter times `1 + 0.1 * N(0, 1)`, drawn on the CPU from seed 20261204
  (the same on every device). Eager bfloat16's perplexity on the first group goes from 34.2 to 55.9 (CPU). The lost
  script's perturbation is not known; a journal quotes eager's perplexity 70.070 under it.
- It is judged as check 1 is, against eager copies of the perturbed model. The compile cache is the directory
  `TORCHINDUCTOR_CACHE_DIR` (= `HILL_CACHE`) names; the output says how many files it held at the start.

**Check 4 (`after.py`)**
- The events, in order, nothing undone: prompts of 24 and of 100 tokens (20 steps each, the text's own tokens);
  a second callable for a batch of 2 (12 steps, kept alive); `model.norm.weight` and
  `layers[14].mlp.down_proj.weight` times 1.01 in place; 10 calls while `model.train()`, then `model.eval()`.
- One timing: the cache back to the timed prompt, bench.py's settling (at least 100 calls and 3 s), the prompt
  again, **the idle context**, then 400 calls timed as one block with a synchronization after every call. The idle
  context stands directly in front of the timed block, behind the settling, because an event's rebuild happens in
  the first calls after it (tools/patch_after.py puts it in the same place).
- An event or a timing that raises counts as one failure and the next event is made.

**After the deadline (`states.py`, `run_checks.py`, `verdict.py`)**
- A state's fingerprints are made from its directory, not from git: `tree` (everything), `compiler` (`torch/`,
  `engine/`, `rust/`, `test/`). "Changed" is against the side's first official row. `changed_compiler` = source,
  engine library, options (`hill_config.py`, `reusable/`), or a `SIDE/start_state.txt`.
- `same_as` and `tests_from` name the first row **that the harness counted**: a refused row is not checked, so
  nothing is taken from one.
- Check 5 is run when a side has a state that changed the compiler's source: on each such source and on the
  starting source. The longer vm files (test_vm_modes, test_rust, test_vm_gate in four shards by class,
  test_vm.py with the GPU) on the side's last source and its starting source. Inductor's GPU tests for a
  torch.compile source that differs outside `torch/_dynamo`: the patterns `linear embedding scaled_dot_product
  softmax index_put rsqrt silu` (README_tc.md leaves the patterns to the side).
- GPU lanes: 2 by default, limit 1500 s a job (`accjob.sh`'s default); `after` through `gpu_timed` (900 s).
- **Check 3 as two jobs**: `decode_NAME` with a new cache `work/checks/cache_x_NAME`, `xcache_NAME` behind it with
  the same directory. `xcache_NAME` is not run when `decode_NAME` left no result.
- A job that ended without its result is the state's failure ("the check does not run on this state") unless its
  record has `"error"`: the memory guard's stop for the container's memory (as tools/patch_run_checks.py), the
  queue's refusal (status 75), told to stop (143), a missing directory or wrapper, a missing prerequisite. Those
  are `pending` ("still to run") and the next `run_all.sh` runs them.
- A test file of a later source is held against the starting source's only when the starting source's ran to the
  end; the four gate shards of the starting source are taken together (as tools/patch_verdict_shards.py). Until
  then the state waits (`pending`). `shared(mine, base)` is this rewrite's: the published tool names the function
  and not what it returned.
- A state that fails the programs check is `fail` (mktask.sh's comment and tools/programs/patch_verdict.py say
  `fail`; TASK.md says "struck"). The file read is `acc/out/programs_NAME.json`, written by
  `tools/programs/states.py` (both parts) or by the job `programs_NAME` (the announced part).
- A failing test is named with its class (`test_x (__main__.TestY.test_x)`): the third climb's verdict.py compared
  the bare method name.
- A result file made under the development switch (`"device": "cpu"`) is not a result for `verdict.py`: the check
  is `still to run` and the line names the file to remove (section 3.5, `fakeD`).
- A probe result that has no entry for a probe of `common.PROBES` was made by another `probe.py`: it is not a
  result either (`still to run`, the line names the file to remove), not a failure (section 3.5).
- `run_all.sh` refuses to run before both sides' deadlines have passed (`--dry-run` and `HILL_BEFORE_DEADLINE=1`
  aside): the checks would take the GPU from the two sides.

## 6. Interfaces, and what is still missing around the scripts

**Nothing in a published file had to change** (`bench.py`, `measure.py`, `check.py`, `tools/*`), and `tasks.json`
is as it was. What the scripts rely on, and what was run of it:

| Interface | What the scripts do | Run today? |
|---|---|---|
| `check.py` (kinds `probe`, `decode`; `--speed`: `after`) | `--tree --config --out`; probe: `"probes"` (name -> `followed`/`right`/`right_after_undo`/`raised`); decode, after: `"lines"`, `"failed"`; after: the only top-level floats are the five speeds | check.py's own judging lines on the scripts' real outputs, CPU and GPU (`exp/as_check.py`): yes. The scripts through the queue with check.py's command line and limit: yes (section 4). `./check` itself: not by this rewrite (it takes the side's one place in the queue and writes into the side's directory). The side at work in `llm/tc` ran `./check llm tc` and `./check llm tc --speed` on its own state at 01:01 UTC: section 4.6 |
| `tools/checkstart.sh` (its judge of the three outputs) | the same keys | its own judge on the real outputs, CPU and GPU (`exp/as_checkstart.py`): yes |
| `tools/after.sh` | `./acc/run_all.sh --kinds timed,gpu --lanes 2`, then `--kinds cpu`; reads `acc/out/jobs.jsonl` (records with `"error"`), then `acc/verdict.py` | `--dry-run` on a fabricated root: yes. For real: no (no deadline, no state) |
| `tools/mkprior.sh` | `acc/out/verdicts.json`: `"complete"`, `"made_utc"`, `"rows"[SIDE][]` with `utc`, `qps`, `state`, `why`, `note` | its reader on a fabricated verdicts.json (`exp/as_mkprior.py`): yes |
| `tools/patch_after.py`, `patch_run_checks.py`, `patch_verdict_shards.py`, `tools/programs/patch_verdict.py` | each finds its mark (`def IDLE_CONTEXT(`, `def memory_stop(`, `def _gate_together(`, `def programs(s):`) and changes nothing | yes, on copies |
| `tools/programs/states.py` (another agent's) | imports `acc/states.py` (`states()`, `order()`), writes `acc/out/programs_NAME.json`, which `verdict.py` reads and the job `programs_NAME` also writes (a file that is there is not made again) | its `--dry-run` on the fabricated root: yes |
| `tools/programs/run.py` | called as `check.py --programs` calls it (`--side --tree --config --suite --out`) | no: the command line is copied from check.py; the job was run with a stand-in |
| `tools/survey.py` | `common.load()`, `common.Lane`, `common.PREFIX`, `common.torch` | see section 3.7 |
| `tools/idle_context.py` | `make()`, through `common.idle_context()` | with the harness's dry stand-in (`HILL_DRY=1`): yes. Real contexts: yes, five in every `after.py` run of section 4.4, each `"ok": true` |
| `tools/gpuq.py`, `tools/accjob.sh`, `acc/gpu*` | exit statuses 75 (refused), 143 (told to stop), 137 with the guard's line | with stand-in wrappers: yes. The real queue through `acc/gpu_lane`: yes (section 4). One job was stopped at its limit: the queue's status for that is 124, which `run_checks.py` does not tell apart on purpose (a job that left its result is judged by it; one that left none is the state's failure: its check does not run in the limit) |
| `tools/guard.py` | the CPU jobs run under it; its line `guard: stopped at X GB held, container at Y of its limit` | the real guard on the CPU lanes of a fabricated root: yes; its memory stop: a fabricated log line |

Still missing, and not this rewrite's to make:

- `llm/tc/tests` was missing when the scripts were written and is there since 23:07 UTC (not this rewrite's):
  check 5 for a torch.compile state that changed the compiler's source runs its tests from there. Without the
  directory the job is recorded as "could not be started" and the state waits (`pending`); it is not failed.
  No job of check 5 was run on a real state.
- `start.sh`, `setup.sh`, and so `llm/SIDE/deadline`: `run_all.sh` refuses without a deadline that has passed
  (`--dry-run` and `HILL_BEFORE_DEADLINE=1` aside). The refusal is this rewrite's (the third climb's script had it).
- Real recorded states: `states.py` reads `hill_config.py` / `hill_config_state.py` in the state and
  `STAMP_SHA.boot` beside it, as measure.py's `snapshot()` and `materialize()` name them. Since 23:16 UTC a side is
  at work in `llm/tc` (the restoration of the ninth climb's state) and has four official rows by 01:01 UTC; `python3
  -I -B llm/acc/states.py`, which only reads, printed them with their trees (`tc_00 ... 0 files changed`, `tc_01`
  to `tc_03 ... 7 files changed (options) ... a state of its own; tests as tc_00`, `order of the checks: tc_03
  tc_00 tc_02 tc_01`): the layout is the one assumed. None of the checks after the deadline was run on those
  states. **That log has no start row**: `states.py` takes a side's first official row as its start row, as the
  published logs have it ("start: the stock configuration, the model as it is written" is the first official row
  of both sides in `results/run9`). In `llm/tc/log.jsonl` the first row is already `mode="reduce-overhead"`, so
  it is taken as the start: it would not count as a state that changed the compiler, and the programs check would
  not be run on it. Before the checks after the deadline are run on such a log, either the start row has to be
  its first official row or `SIDE/start_state.txt` has to say that the start is not the stock configuration.
- The lost scripts' exact probes, layers, factors and the perturbation of check 3 are not recoverable: section 5
  is this rewrite's. A state that passed the ninth climb's checks is not thereby shown to pass these, and the
  reverse.

Found and left alone: `llm/vm/boot/__pycache__/sitecustomize.cpython-312.pyc` (written 18:20:23 UTC by a process
that had the boot directory on its `PYTHONPATH`; none of this rewrite's commands did), and
`llm/acc/__pycache__/common.cpython-312.pyc` (written 01:01:48 UTC on 5 December by the side's `./check llm tc`:
check.py starts a script with `python -I`, which writes the bytecode of the `common` it imports beside it; every run
of this rewrite had `-X pycache_prefix` or `-B`). `llm/acc/gpu.log` is the wrapper's own record of this rewrite's 31
jobs in the queue and was left where `tools/accjob.sh` writes it.
