# The restore of the harness in `/home/dev/local/hill10` (4 December 2026)

Written by the agent that did the restore. What is said to have run was run, and its output is under
`work_setup/`. What was read and not run says so, and what was concluded and not checked says (inferred).

## 1. Where it stands

- The published files of the ninth climb are in the layout the code expects, with `<the experiment>` replaced by
  `/home/dev/local/hill10`. Task `llm` has its two sides and a `base` side: a tree, a boot directory, the
  configurations, and for `vm` the engine's crate and the two build scripts.
- Without the GPU these work: `run` (CPU and queue), the queue in a dry run and for real with shell payloads,
  `measure` and `check` in a dry run, `build_rs.sh`, `build_pass.sh`, the import of each tree, and everything
  `llm/bench.py` does before its first use of the device.
- **No measurement on the GPU ran**: no `measure llm eager`, no start row, no vm final configuration. The pod's
  driver refuses to initialize (cuInit error 919, "GPU fabric is not ready"). Section 5 has the commands.
- `tools/test_queue.py` AS PUBLISHED FAILS against `measure.py` as published (38 assertions, one cause: section 4.3).
  A copy that differs in three notes passes.
- `check` on a real state, the programs check, every tool of a climb's preparation and aftermath, and the tasks
  `generate`, `yolov3` and `train` do not run: section 7 says what each lacks.

## 2. This pod's workaround while its GPU is down (not part of the harness)

Every Python process of the restore ran with `CUDA_VISIBLE_DEVICES=""` and `CUDA_FABRIC_INIT_TIMEOUT_MS=1` (with the
first alone, every `torch.cuda` call still waits 30 s for the fabric). Both are set in
`work_setup/restore10/env.sh`, which the restore's own commands source; **neither is in any file of the harness**.
Before the commands of section 5 are run, `CUDA_FABRIC_INIT_TIMEOUT_MS` must be unset in the shell that runs them
(`measure.py` and `run --gpu` take `CUDA_VISIBLE_DEVICES` out themselves; nothing takes the other one out).
`env.sh` also keeps Python's bytecode caches and temporary files inside `hill10` (`PYTHONPYCACHEPREFIX`, `TMPDIR`),
so that the restore writes nothing into the PyTorch checkout, the transformers checkout or the environment.

## 3. Every file, by origin

Paths are relative to `/home/dev/local/hill10`. P = `/home/dev/local/explanations/two-compilers-one-model`.

### 3.1 Published, as is: only `<the experiment>` became `/home/dev/local/hill10` (86 files)

Installed by `work_setup/restore10/01_published.py`; source, number of replacements and both checksums of each are
in `work_setup/restore10/manifest_published.json` (386 replacements in all).

| Files here | Published source |
|---|---|
| `RULES.md`, `run`, `measure`, `measure.py`, `check`, `check.py` | `P/code/run9/` |
| `prompt_tc_TASK.txt`, `prompt_vm_TASK.txt` for the four tasks (8) | `P/code/run9/` |
| `tools/`: 32 of the 37 published files (all but the five of 3.2) | `P/code/run9/tools/` |
| `tasksrc/TASK/bench.py`, `tasksrc/TASK/TASK.md` and the copies `TASK/bench.py`, `TASK/TASK.md` (16) | `P/code/run9/TASK/` |
| `TASK/tc/README.md`, `TASK/vm/README.md` (8) | `P/code/run9/TASK/README_tc.md`, `README_vm.md` |
| `TASK/SIDE/start_config.py` and `TASK/SIDE/config.py`, the same file twice (16) | `P/results/run9/TASK/SIDE/start_config.py` |

TASK is `llm`, `generate`, `yolov3`, `train`. The copy `TASK/bench.py`, `TASK/TASK.md` is what `tools/mktask.sh`
would make (its line 37); mktask.sh itself cannot run (section 7).

### 3.2 Published and adapted (5 files)

| File | Line | What | Why |
|---|---|---|---|
| `tools/mktask.sh` | 26 | `A=${HILL_ACC_SRC:-/home/dev/local/hill9}` | `<the experiment>` stood for ANOTHER directory here: the file's own header (lines 10 to 12) says the checks' scripts are taken from the climb before ("hill9 takes hill8's copies"). With `hill10` the script would copy each script onto itself through `sed f > f` and empty it. (inferred) The ninth climb's line named `hill8`; `hill9` is the climb before seen from here. Neither directory is on this machine. |
| `tools/after.sh` | 32 | `P=${HILL_PRIVATE:-/home/dev/local/hill10_private}` | the private directory beside the experiment, not the experiment (its own comments say so) |
| `tools/checkstart.sh` | 52 | `PRIV=${HILL_PRIVATE:-/home/dev/local/hill10_private}` | the same |
| `tools/gpuq.py` | 29, 58, 63 | `/home/dev/local/cfgloop/r28` became `/home/dev/local/hill10/machine` (the docstring's line, `EXCL`, `SHARED`, `WANT`) | the machine's lock scripts were under a directory the restore may not read, and they were not published |
| `tools/guard.py` | 14 | `/home/dev/local/cfgloop/guard/tb_guard_copy.py` became `/home/dev/local/hill10/machine/tb_guard_copy.py` | the same |

The other lines of these five files are as published (with the replacement of 3.1). The edits of gpuq.py and
guard.py are recorded in `work_setup/restore10/manifest_adapted.json`.

### 3.3 Written new

| File | From which description | Checked how |
|---|---|---|
| `tasks.json` | `measure.py` and `check.py` read `unit`, `check_kinds`, `check_limit_s` | units of `llm` and `generate` are those of the published rows; units of `yolov3` and `train`, the order of the tasks and of `check_kinds` are (inferred) from check.py's docstring and the TASK.md files; 420 s is in generate's TASK.md |
| `cores.json` | RULES.md and the READMEs: six own cores per side, the timing cores | the same numbers as the old machine's (published rows: `cores "0-7"`, `prepare_cores "20-25"`, `"26-31"`, `"32-37"`, `"38-43"`), and right for THIS machine: all on NUMA node 0 (0-47, 96-143), where the GPU is (PCI 0000:86:00.0, node 0); the timing cores' twins 96-103 are in nobody's set; `llm` and `generate`, the pair that runs together, do not overlap. So no core number in a README had to change. |
| `cores_dry.json` | `tools/test_queue.py`: "cores_dry.json has its entry now"; "Run it under `taskset -c 126-127`" | the test and the dry run by hand ran on it |
| `KEEP_CHUNKS` (empty) | RULES.md, `measure.py` line 165, the published rows (`keep_frame_chunks: true`) | the dry run sets `HILL_KEEP_CHUNKS`; the real path not run |
| `machine/gpu_excl.sh`, `machine/gpu_shared.sh` | the headers of `tools/dry_excl.sh` and `tools/dry_shared.sh`, which say what they differ in from the machine's scripts | section 4.5. **It is the experiment's own lock: no other work on this machine takes it** (section 7) |
| `machine/tb_guard_copy.py` | the docstring of `tools/guard.py`: `resident(pid)`, `memory_in_use()` | `run` prints `guard: peak N GB`; `memory_in_use()` returned 0.105 |
| `TASK/acc/gpu`, `gpu_timed`, `gpu_lane` (12) | printed by the loop of `tools/mktask.sh` itself (its lines 49 to 52), run alone | not run: the scripts they serve are lost |
| `tasksrc/TASK/tools/mktree.py`, `TASK/tools/mktree.py` (8) | the third climb's `tools/mktree.py` from the HISTORY of the published repository (`624b966^:code/run3/tools/mktree.py`), with its line `H = "/home/dev/local/hill10/TASK"` | (inferred) that the ninth climb's file was the same; not run |
| `llm/{tc,vm,base}/boot/sitecustomize.py` | the third climb's text (repository history); `measure.py` lines 215 to 217 write the same two statements for a state | sections 4.1, 4.6 |
| `llm/{tc,vm}/tree/reusable/__init__.py` | the stock text in `tools/putstart.sh` | not imported by anything yet |
| `llm/vm/build_rs.sh` | README_vm.md (what it does, about a minute, the side's cores); the third climb's script (repository history); the cargo command of `torch/CMakeLists.txt` in the checkout | section 4.2 |
| `llm/vm/build_pass.sh` | README_vm.md; the third climb's script | section 4.2 |
| empty directories: `TASK/acc/out`, `TASK/work`, `TASK/programs`, `llm/SIDE/{out,work,cache}` | `tools/mktask.sh`, `measure.py`, `run` | |
| `docs/RESTORE.md` | this file | |

### 3.4 Made by commands from this machine's build

The build: `/home/dev/local/g/pytorch` at commit `18d3510f602f5cda90988d02c2eba80d823fc578` (2 December 23:07 UTC),
torch `2.16.0a0+git18d3510`, a scikit-build-core redirecting editable install: Python in the checkout's `torch/`,
binaries and generated files in `build/install/cp312-cp312-linux_x86_64/torch`.

| Here | Made by | From |
|---|---|---|
| `tools/arena_cache.so` | `/usr/bin/gcc -O2 -fPIC -shared -I/home/dev/local/g/pytorch-env/include/python3.12 -o tools/arena_cache.so tools/arena_cache.c` | the published `tools/arena_cache.c` |
| `build/lib`, `build/include`, `build/_C.cpython-312-x86_64-linux-gnu.so`, `build/_rust.cpython-312-x86_64-linux-gnu.so` (919 MB) | `work_setup/restore10/04_build_copy.sh` (`cp -rL`) | the build's install directory: the shared copy of the binaries that `tools/overlay.py` links to |
| `cargo-home/registry` (37 MB) | the same script | the checkout's `build/cargo-home/registry`, so that cargo builds offline |
| `llm/{tc,vm,base}/tree/torch` | `HILL_BUILD_SRC=work_setup/restore10/build_src python3 -I tools/overlay.py DEST`: "2804 files copied, 337 linked" each | `build_src/tree/torch` is a view of links that merges the checkout's `torch/` with the install directory, so that the published overlay.py runs unchanged on this kind of build |
| `llm/vm/tree/engine/torch/_rust` | `rsync` | the checkout's `torch/_rust` (`diff -r` clean) |
| `llm/vm/tree/rust/passes` | copy; `Cargo.toml` line 12 now `path = "../../engine/torch/_rust/sdk"` | the checkout's `test/vm_passes` |
| `llm/vm/tree/test/{test_vm.py,test_vm_modes.py,test_vm_gate.py,test_rust.py,vm_passes}` | copy | the checkout's `test/` |
| `llm/vm/target_engine` (125 MB), `llm/vm/target`, `llm/vm/work/cargo.log` | the two build scripts, in section 4.2 | left in place: with them a build after a small change took 20 s, without them the first took 74 |

### 3.5 The restore's own files (not part of the harness)

- `work_setup/restore10/`: `01_published.py` to `05_llm_sides.sh` (what made the above), `06_dry_manual.sh`,
  `07_real_queue_cpu.sh`, `09_llm_prereq_cpu.py` (verification), `env.sh`, the two manifests, `build_src/`.
- `work_setup/*.log`, `work_setup/real_queue_cpu_1/` (the queue directory and `gpu.log` files of section 4.5, moved
  out of the harness), `work_setup/test_queue_longnote.py`, `work_setup/pycache`, `work_setup/tmp`.
- `work_dry/`: the roots of two runs of the queue's test and of the dry run by hand.
- `machine/gpu_timed.lock`, `machine/gpu_want/`, `machine/__pycache__`: made by the first real job.

### 3.6 Not the restore's: another session wrote these while the restore ran

`tools/programs/` (four Python files by 18:05 UTC), `tasksrc/programs/` (empty) and `work_setup/programs/scratch/`.
The restore did not read, write or use them.

## 4. Verification: commands and outputs

All from `/home/dev/local/hill10` with `work_setup/restore10/env.sh` sourced.

### 4.1 Each side imports torch from its own tree

    $ /home/dev/local/hill10/run llm vm python -c "import torch, torch.vm; print(torch.__file__)"
    /home/dev/local/hill10/llm/vm/tree/torch/__init__.py
    guard: peak 0.5 GB
    $ /home/dev/local/hill10/run llm tc python -c "import torch, torch.vm; print(torch.__file__)"
    /home/dev/local/hill10/llm/tc/tree/torch/__init__.py

`torch._C`, `torch._rust`, `libtorch*` and `libc10*` are loaded from `/home/dev/local/hill10/build/`; the build's
finder is gone from `sys.meta_path`; `functorch` and `torchgen` still come from the checkout. `tree/torch` of the
three sides of `llm` is the same (`diff -r --no-dereference` clean). The base tree through its boot directory:
`/home/dev/local/hill10/llm/base/tree/torch/__init__.py`, and `torch.vm.library.decode_step.plain`,
`decode_step.passes`, `host.after_calls` are there.

One test of the vm tree on the CPU, as README_vm.md says to run it (from `llm/vm/tree`):
`run llm vm python test/test_vm.py -k test_an_instruction_that_nothing_uses_stays_where_it_can_fail_cpu`:
"Ran 1 test in 6.197s OK".

### 4.2 `build_rs.sh` rebuilds the engine and the tree loads the rebuilt one

- First build: `installed: .../llm/vm/tree/torch/_rust.cpython-312-x86_64-linux-gnu.so`, 1 min 13.6 s, status 0.
  The tree's library is then a file of its own, sha256 `bf52c5fc8d1e...`, equal to
  `llm/vm/target_engine/release/lib_rust.so` and different from the build's copy (`19271a510c29...`);
  `torch._rust.__file__` on the vm side is the tree's file.
- After a `touch` of a source: 20.3 s, "Compiling torch_rust" once, the same checksum, a new time on the file.
- With one line added to the module's init (`m.add("hill10_restore_marker", 20261204)?;`): checksum
  `924fc3831b5d...`, and `torch._rust.hill10_restore_marker == 20261204` on the vm side, absent on the tc side.
  The line taken out again: `bf52c5fc...` again; the crate equals the checkout's again.
- `build_pass.sh`: 0.48 s, `built: .../llm/vm/tree/rust/libvm_passes.so`; `torch.vm.load_passes(...)` of it
  returned a dict with `fuse_rmsnorm`, `strict`, `panics`.
- Afterwards the vm tree was put back as overlay.py made it: `_rust.*.so` a link to `build/`, no
  `libvm_passes.so`, the passes crate's `Cargo.lock` from the checkout (build_pass.sh has no `--locked` and had
  reordered it).

### 4.3 `tools/test_queue.py`

    $ taskset -c 126-127 python3 -I /home/dev/local/hill10/tools/test_queue.py
    seed 6516, scale 60: 120 s of sides (120 min of their time), 129 s in all; ...
      tickets 194: 90 timed and 94 untimed ran, 10 cancelled with their commands; 113 pairs of untimed jobs shared the GPU; ...
    FAILED  generate/vm measure job 1 (hang): status 1, 0 rows: ... it is 5 characters; an explanation is at least 80. ...
    ...
    FAIL: 38 assertions
    exit status 1

**One cause.** The published test hands in its officials with the notes `job N` (line 233) and
`handed in before the deadline` (line 310); the published `measure.py` refuses an official note under 80
characters once a task has started (its lines 100 to 115, "New in hill9"), and the test's root has `start_time`.
33 of the 38 are that refusal; the other five follow from the deadline piece's refused hand-in (its blocker is
then never waited for: one ticket left, four processes alive at the end; they ended by themselves). The test's
own docstring says it was "NOT RUN in hill8 nor in hill9". The published file was left as it is.

`work_setup/test_queue_longnote.py` is the same file with those three notes made longer than 80 characters
(`diff` shows three lines):

    $ taskset -c 126-127 python3 -I /home/dev/local/hill10/work_setup/test_queue_longnote.py
    seed 6720, scale 60: 120 s of sides (120 min of their time), 135 s in all; ...
      tickets 194: 76 timed and 109 untimed ran, 9 cancelled with their commands; 128 pairs of untimed jobs shared the GPU; server outages 3.0 s, 0.0 s
      commands: check 11, hang 9, killed 9, left 15, official 12, official_5 1, over 10, quick 9, refused 24, timed 25, untimed 25
      waits (their seconds): median 254, 90% 403, max 690; closest to its printed bound: 62%
      officials and quick looks alone on the GPU (their seconds): median 33, max 91 (limit 90)
      stopped at their limit: 14 tickets
    PASS: all nine hold
    exit status 0

### 4.4 The dry run by hand (`HILL_DRY=1`, `tools/dry_excl.sh`, `tools/dry_shared.sh`, `tools/dry_bench.py`)

`work_setup/restore10/06_dry_manual.sh`, log `work_setup/dry_manual_1.log`: a root under `work_dry/` with two fake
sides of `llm`, time compressed 30 times. Every command ended with the status it should:

| Command | Result |
|---|---|
| `run llm tc --gpu --limit 60 sh -c ...` | ticket 1 (timed), `CUDA_VISIBLE_DEVICES=[]`, status 0; "no server was running for the queue: started one" |
| `run llm vm --gpu --untimed --limit 60 sh -c ...` | ticket 2 (untimed), status 0 |
| `measure llm tc` | "quick measurement of llm tc: 5047 tokens/s", jobs untimed, timed |
| `measure llm tc --official "too short"` | "measure: REFUSED ... it is 9 characters; an explanation is at least 80", status 1 |
| `measure llm tc --official "<165 characters>"` | "snapshot a918e40412 (0 files changed since the start)"; "official measurement of llm tc: 4969 tokens/s (runs: 4965, 5016, 4969 ...)"; "counts as a result: True"; jobs untimed, timed, untimed |
| `measure llm vm --official "<165 characters>"` | the same, 4972 tokens/s |
| `check llm tc` | "probe: dry, 61 s", "decode: dry, 61 s" |
| `check llm vm --speed` | "after: dry, 61 s" (one timed job) |
| `measure llm eager` | "eager reference of llm: 502 / 501 tokens/s (... runs: 502, 496, 503) -> .../llm/eager.json" |

14 tickets done, none left. The numbers are `dry_bench.py`'s stand-ins. The dry server was then stopped by its pid.

### 4.5 The real queue with payloads that are shell commands (no Python payload, nothing touches the GPU)

`work_setup/restore10/07_real_queue_cpu.sh`, log `work_setup/real_queue_cpu_1.log`. This is the path that uses
the three new files of `machine/`, the guard and `cores.json`.

    timed-job: cores 0-7; CUDA_VISIBLE_DEVICES is unset          (run llm tc --gpu)
    untimed-job: cores 26-31; CUDA_VISIBLE_DEVICES is unset      (run llm vm --gpu --untimed)
    no-gpu-command: cores 26-31; CUDA_VISIBLE_DEVICES  is []     (run llm vm)
    guard: peak 0.0 GB

- A timed job handed in while an untimed one ran started 0.17 s after that one ended ("3 s for the machine's
  lock"); two untimed jobs overlapped (the second started and ended inside the first).
- One place: a second GPU job of `llm/tc` while its first ran: "gpuq: REFUSED: llm/tc has ONE place in the GPU
  queue and it is taken by: ...", status 75.
- The limit: a job of 3 s that slept 300 s and left a `setsid nohup` child: "ticket 7 STOPPED at its limit of 3 s
  ... status 124 (limit); 1 process(es) it left behind were killed"; none of its processes alive afterwards.

The server was then stopped by its pid, and `queue/` and the two `gpu.log` files were moved to
`work_setup/real_queue_cpu_1/`, so the harness has no queue directory, as before.

### 4.6 What `llm/bench.py` needs before its first use of the device (its line 246)

`work_setup/restore10/09_llm_prereq_cpu.py`, through `run llm SIDE python ...`, with bench.py's own statements up
to `model.cuda()`; logs `work_setup/llm_prereq_cpu_{tc,vm}.log`. Both sides the same:

    arena_cache.so: installed, keeping freed chunks; small allocs so far 0
    hill_gate: <class 'hill_gate.Gate'>
    torch 2.16.0a0+git18d3510 /home/dev/local/hill10/llm/vm/tree/torch | cuda available: False | threads 36 | cores [26, 27, 28, 29, 30, 31]
    transformers 5.16.0.dev0 /home/dev/local/d/transformers/src/transformers | pyarrow 25.0.1
    model: Qwen3ForCausalLM layers 28 hidden 1024 parameters 596049920 dtype torch.bfloat16
    text 1285622 characters; tokens (95183,) windows (32, 128) groups 4 pool [(8, 1), (8, 1), (8, 1), (8, 1)]
    one eager decode step on the CPU: (8, 151936) torch.bfloat16 0.26 s; cache layers 28 position 65 next tokens [17, 2969, 576, 16, 1154, 315, 364, 279]
    build: /home/dev/local/hill10/llm/vm/config.py -> function step (not called)
    build: /home/dev/local/hill10/llm/vm/start_config.py -> function step (not called)
    build: /home/dev/local/explanations/two-compilers-one-model/results/run9/llm/vm/config.py -> function step (not called)

So the checkpoint, the text, the tokenizer, `StaticCache`, the frame-chunk wrapper and the gate module load, one
eager step runs on the CPU, and `build(...)` of the two stock configurations and of the vm final configuration
returns a callable on this build. **How far this goes:** no callable was called, nothing was compiled, and
nothing of bench.py behind line 246 ran. Of `measure.py` only the dry run ran: its launch of bench.py under
`taskset` and the guard, the move onto the timing cores, the look at the machine (`nvidia-smi`) and the idle CUDA
context (`tools/idle_context.py`, `tools/hold.py`: `libcuda.so.1` is installed) are not verified here.

### 4.7 Smaller checks

- `tools/arena_cache.so`: "small allocs during 200 deep recursions: 1200 reused: 1194".
- `python3 -I tools/cores.py timed`: `0-7`; `lanes(2)`: `['0-3', '4-7']`; `cpu_lanes('llm')`: `['20-22', '23-25', '26-28', '29-31']`.
- Writes outside `hill10`, looked for at the end (files newer than 17:39:30 UTC, before the restore's first import
  of torch): none in the install directory, the checkout's `test/`, `functorch/`, `torchgen/`, the transformers
  checkout, the environment's site-packages, the data directories, the benchmark checkout, `~/.cache/huggingface`,
  `~/.cache/torch`, `~/.cargo/registry`, the published repository (its `git status` is clean). In the checkout's
  `torch/` there are three bytecode files of 17:42 and 17:43 UTC (`_rust_inductor/__pycache__/lower*.pyc`,
  `testing/_internal/__pycache__/common_device_type*.pyc`): (inferred) another session's test runs from the
  checkout. The restore's processes import torch from hill10's trees and write their bytecode under
  `work_setup/pycache`, where there is none for the checkout's `torch/`. The files that appear in
  `/tmp/torchinductor_dev` are not the restore's either: its caches, `llm/*/cache`, are empty.

## 5. To run once the GPU works

**None of these ran.** In a shell WITHOUT the two variables of section 2 (`unset CUDA_VISIBLE_DEVICES
CUDA_FABRIC_INIT_TIMEOUT_MS`), with nothing else on the GPU and nothing on cores 0-7 and 96-103, in this order.
The first command starts the queue's server (it stays; `queue/`).

1. The eager reference (three processes of `bench.py --phase eager`, one timed job; writes `llm/eager.json`):

       /home/dev/local/hill10/measure llm eager

   Should print `eager reference of llm: 230 / 228 tokens/s (with / without a synchronization after every call;
   runs: ...) -> /home/dev/local/hill10/llm/eager.json`. Published: 229.7 / 228.1, runs 225, 231, 230.

2. The stock start row of `torch.compile`, on the untouched tree `llm/base/tree` (rows go to `llm/base/log.jsonl`):

       python3 -I /home/dev/local/hill10/measure.py llm base --name tc_stock --config /home/dev/local/explanations/two-compilers-one-model/results/run9/llm/tc/start_config.py

   Should print `official measurement of llm tc_stock: 1044 tokens/s (runs: ...; eager's reference 230)`,
   `without a synchronization after every call: 985 tokens/s`, `results right: True; kept until the block's
   synchronization and right: True (error against the wider precision over eager's: 1.06)`, and every probe true.
   Published: 1,044 / 985; five runs there (992, 1039, 1061, 1069, 1044), because the first three differed by
   more than 5%.

3. The stock start row of `torch.vm`:

       python3 -I /home/dev/local/hill10/measure.py llm base --name vm_stock --config /home/dev/local/explanations/two-compilers-one-model/results/run9/llm/vm/start_config.py

   Published: 1,005 / 990 (runs 980, 1005, 1030), error figure 1.10, every probe true.

4. The vm final configuration:

       python3 -I /home/dev/local/hill10/measure.py llm base --name vm_final --config /home/dev/local/explanations/two-compilers-one-model/results/run9/llm/vm/config.py

   Published last row: 8,296 / 9,017 (runs 8271, 8296, 8296), error figure 1.43. **But that row's state is this
   configuration PLUS a change in two files of the tree** (`torch/vm/library/layer_products.py` and
   `skinny_linear.py`: its row's `changed`), and that change was not published. This configuration on a tree as at
   the start is the published row before it: **8,275 / 9,018** (runs 8275, 8261, 8284), and one quick look
   8,254 / 9,021 (the side's journal, 03:46: "tree as at the start but config.py"). This build's commit is dated
   before the ninth climb's start rows, and the checkout's `torch/vm` is clean, so (inferred) 8,275 is the number
   to expect here, not 8,296. The two differ by 0.25%.

A difference from the published numbers is a finding to report. A measurement that prints `DISTURBED BY STRAYS`
or `DISTURBED` (the row's `strays`, `disturbed`) is reported as disturbed and taken once more. Each row also says
whether the idle context was made (`THE IDLE CONTEXT WAS NOT MADE` otherwise) and whether the callable was steady.

These differ from how the published rows were taken in one thing: a `base` row prepares on the timing cores, a
side's start row (`tools/startrows.sh`) on the side's own six cores. `tools/startrows.sh llm` would take the
eager reference and both sides' own start rows and write them into TASK.md, but its survey step needs
`llm/acc/common.py`, which is lost.

## 6. What failed or could not run

- Every measurement on the GPU (section 5): not run, on the coordinator's instruction.
- `tools/test_queue.py` as published: fails (section 4.3).
- `check llm tc --programs`: "python: can't open file '/home/dev/local/hill10/tools/programs/run.py'",
  "programs: FAILED to run (status 2): nothing judged".
- `bash tools/mktask.sh llm`: "mktask: /home/dev/local/hill9/llm/acc is not there", status 2.
- `python3 -I tools/fill_start.py llm`: "fill_start: llm has no eager reference (measure llm eager)", status 1.
- Slips of the restore itself: (a) the first compile of `arena_cache.so` went through `/usr/lib/ccache/gcc`, which
  may have written a cache entry outside `hill10`; it was compiled again with `/usr/bin/gcc`. (b) The two
  processes of section 4.6 ran at the same time, each with torch's default thread pool on six cores: twelve cores
  busy for about 30 s, which is wider than the eight the restore was allowed. (c) A scan for paths that do not
  exist did a `stat` of the paths under `/home/dev/local/cfgloop` that the tools name; nothing there was read.

## 7. What the harness lacks before a climb could start

By tool: the missing file or step that stops it. "Read" means concluded from the code, not run.

| Tool | Stops at |
|---|---|
| `measure` (real) | never run with the GPU: section 5 comes first |
| `tools/test_queue.py` | its three short notes against measure.py's rule of 80 characters (ran: section 4.3) |
| `check TASK SIDE`, `check --speed` | `TASK/acc/KIND.py` (`probe.py`, `decode.py`, `after.py` for `llm`): lost (read) |
| `check TASK SIDE --programs` | `tools/programs/run.py` and the programs in `TASK/programs/` (ran) |
| `tools/mktask.sh` | the checks' scripts (`$HILL_ACC_SRC/TASK/acc`, default `/home/dev/local/hill9`), then `tools/programs/patch_verdict.py`, `acc/verdict.py`, `acc/run_checks.py`, `acc/after.py`, `tasksrc/programs/` (ran: the first; read: the rest) |
| `tools/accjob.sh` and `TASK/acc/gpu*` | nothing to call them: the checks' scripts (read) |
| `tools/startrows.sh` | needs the GPU; its survey (`tools/survey.py`) needs `llm/acc/common.py`, and for `generate` and `train` `task_common.py` (read) |
| `tools/fill_start.py` | `TASK/eager.json` and one official row per side (ran). Until then `llm/TASK.md` and `generate/TASK.md` hold the OLD machine's start rows between the markers |
| `tools/checkstart.sh` | `check --programs`, the checks, and `/home/dev/local/hill10_private/run_programs.py` (read) |
| `tools/putstart.sh` | `configs/TASK_SIDE_start.py` (`configs/` is lost) and earlier climbs' states (read) |
| `tools/putskill.sh`, `tools/putprof.sh` | their sources under `/home/dev/local/cfgloop/v4/` (read) |
| `tools/mkprompts.py` | `TASK/SIDE/SKILL.md`, `PROF.md`, `as_written.txt` (read). The eight published prompts are in place, but they say "the ninth climb" and name `SKILL.md`, `PROF.md` and `prior/`, which are not there |
| `tools/mkprior.sh` | `summaries/`, `docs/`, `/home/dev/local/hill10_private/climb*`, `setup.sh` (read) |
| `tools/after.sh` | `TASK/SIDE/deadline`, the checks, `tools/programs/states.py`, `/home/dev/local/hill10_private/run_states.py` (read) |
| `tools/audit.py`, `tools/tokens.py`, `tools/account.py`, `tools/statesum.sh`, `tools/watch_loop.sh`, `tools/watch_pair.py`, `tools/retire_startrows.py` | a run's rows, `TASK/agents.json`, `queue/log.jsonl` (read; not run) |
| `tools/outside.sh` | not run. It is how the machine's other GPU work goes through the experiment's queue |

Not tools, and also missing:

- **`start.sh` and `setup.sh`** of the ninth climb were not published. Nothing here writes `TASK/start_time` or
  `TASK/SIDE/deadline`.
- **The machine's lock.** `machine/gpu_excl.sh` and `gpu_shared.sh` are new and take a lock that only this
  experiment knows. Another session's GPU work does not wait for a timed job and a timed job does not wait for it,
  unless that work is handed in through `tools/outside.sh`. `measure.py` names foreign processes on the GPU and on
  the timing cores as strays; while the restore ran, another session's test runs were on CPUs 10 to 19 unpinned.
- **Trees and boot directories for `generate`, `yolov3`, `train`** were not made (`05_llm_sides.sh` does it for
  `llm`; the same steps with the task's cores in the two build scripts).
- **`llm/tc/tests`**, which README_tc.md names for the side's tests (the checkout's `test/` at the build's commit).
- **`prior/`** of every side; tc's `SKILL.md`; both sides' `PROF.md`; `docs/` other than this file.
- **`generate/stock.py`, `generate/task_common.py`** (section 8), and ALSO **`train/stock.py`,
  `train/task_common.py`**: `train/bench.py` line 107 imports `task_common`, and mktask.sh's header names both
  files for both tasks. They are not in the published tree.
- The data are here: `/home/dev/local/suite/dl/qwen3-0.6b`, `.../distilgpt2`, `.../wikitext2/wikitext-2-raw-v1`,
  and `/home/dev/local/g/benchmark` with `torchbenchmark/models/yolov3`.
- Texts as published: RULES.md, the prompts, the TASK.md files and the READMEs speak of the ninth climb, and six
  places hold the publisher's placeholder `<the probes nobody was told of>` (RULES.md:278, tools/audit.py:28,
  tools/checkstart.sh:20). Seven comment lines read oddly after the replacement, text only (mktask.sh:10,
  putstart.sh:4, 13, 52, audit.py:25, after.sh:28, checkstart.sh:20).
- Not verified on a real tree: the snapshot of a side's state by `measure --official` (a git commit of the tree,
  re-created with `git archive`): the dry run did it on a stand-in tree.
- The vm tree's engine library is the link to the build's own (`19271a51...`); `build_rs.sh` on the untouched
  crate gives another binary (`bf52c5fc...`). Whether the old setup built the engine once before the start is
  not known.

## 8. `generate`: what `stock.py` and `task_common.py` must provide

Neither was written. From `generate/bench.py` (line numbers), `generate/TASK.md`, RULES.md, the two start
configurations, `tools/survey.py` and the published rows.

### `stock.py`

- `class Greedy`, about 30 lines, constructed as `Greedy(model, stop_ids, max_new_tokens, pad_id)` (TASK.md).
- Attributes the harness edits on the object between calls, and that a call must follow: `max_new_tokens`
  (bench.py 375: set to 6 and back to `C.NEW`), `stop_ids` (377, 378: a tensor; replaced by `stop_ids[:1].clone()`,
  which must be "only the full stop", so the first id is that of `.`), `pad_id` (TASK.md, check 2).
- `generator(prompts)` with `prompts` of shape [B, L] (timed: [16, 32]) returns `(tokens, lengths)`: `tokens`
  [B, max_new_tokens] with `pad_id` behind a sequence's last token, `lengths` [B].
- The loop (TASK.md): the prompts through the model once; then one token per sequence and step, the most likely
  one; a sequence that produces a stop token leaves the batch; the model's `DynamicCache` is cut down in place
  with `past.batch_select_indices(keep)`; a branch on tensor data at every step (`done.any()`); the remaining
  rows from `nonzero`; results written by index into tensors made before the loop; the loop ends when no sequence
  is left or at `max_new_tokens`.
- It must work for any causal language model of the library with such a cache (RULES.md 127 to 131).

### `task_common.py`

Imported as `C` after `sys.path.insert(0, <directory of bench.py>)` (bench.py 107, 108; survey.py 89).

| Name | Use | What it must be |
|---|---|---|
| `C.use_torch()` | 110 | returns the `torch` module |
| `C.sync` | 113 | called with no argument; `torch.cuda.synchronize()` |
| `C.load()` | 139 | returns `(model, groups, stop, pad)`: DistilGPT2 from `/home/dev/local/suite/dl/distilgpt2` (safetensors), float32, eval, on the GPU, with `model.transformer.h[3].mlp.c_proj.weight` and `model.transformer.h[1].attn.c_proj.weight` (354, 356); `groups` indexable to at least 21 (359, 360), 24 groups of 16 windows by TASK.md (384 sequences); `stop` and `pad` as `generator_for` takes them |
| `C.POOL` | 140 and 13 more | 16: the timed batches are `groups[:C.POOL]` |
| `C.prompts_of(g)` | 140 | the batch of a group: [16, 32] token ids on the GPU |
| `C.prompts_of(g, rows=5)` | 359 | 5 prompts of 32 tokens |
| `C.prompts_of(g, length=20)` | 360 | 16 prompts of 20 tokens. The checks use 12, 24, 50 and 60 tokens and 1, 3, 5, 11 rows (TASK.md), so a window holds at least 60 tokens (inferred) |
| `C.generator_for(model, stop, pad)` | 162, 196 | a `stock.Greedy` over `model` with `max_new_tokens = C.NEW`; called once for the eager copy and once for the original model |
| `C.NEW` | 375 | 48 |
| `C.reference(eager, x)` | 163, 331, 334, 344, 350 | eager's answer for the batch `x`: a dict with at least `"new_tokens"` (163: the number of tokens eager produces for the batch, about 270), and what `judge` and `changed` need: tokens, lengths, the margin of every decision |
| `C.judge(result, ref)` | 221, 286, 335, 344, 350 | `result` is what the callable returned; a dict with `"ok"` (bool) and `"right"`. In the published rows it is `{"ok": true, "sequences": 16, "right": 16, "whole": 16, "with_a_near_tie": 0}` |
| `C.changed(was, now)` | 335 | on how many sequences eager's answer moved between two references (compared with 4) |
| `C.TIE`, `C.NEEDED` | 265 | 0.001 and 0.95 (published rows: `"rule": {"tie": 0.001, "needed_whole": 0.95}`) |
| `C.load_config(path)` | 197 | the module of a configuration file, with `build(model, example_inputs, generator)` |

The rule `judge` applies (TASK.md): token ids, not logits. A sequence is right when its tokens are eager's at
every step before eager's first near-tie (a margin under `TIE` between the two most likely tokens) and, where
eager had no near-tie, its length is eager's too. A result is `ok` when every sequence is right and at least
`NEEDED` of the sequences are eager's whole.

What a rewrite can be checked against, from the published rows of the ninth climb (old machine, same model and
text): eager produces about 17 new tokens per sequence; no near-tie in any of the 384 sequences; on the batch
`pool[1]` the weight probe moves eager on 9 of 16 sequences, the `.data` probe on 11, `max_new_tokens = 6` on 11,
one stop token on 6; eager's speed 1,032 / 1,040 new tokens/s.

Not given anywhere in the published files, so a rewrite must choose and say: the length of a window and how the
windows are cut from the text; how much of the text is tokenized; the four stop ids as numbers (TASK.md names the
tokens: `.`, a newline, ` .`, `?`); the pad id; what else `reference` returns. The lost checks' scripts
(`generate/acc/*.py`) probably import `task_common` too (inferred): what they need of it is not known.
