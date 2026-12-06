# START11: the eleventh climb (tasks `llm` and `seq2seq`, four arms), from "trees ready" to "arms launched"

Written 6 December 2026 by the setup agent. Details, every changed tool and every slip:
`/home/dev/local/cfgloop/r31/setup/NOTES.txt`. Nothing here starts the climb: `start.sh llm seq2seq` does, and it
has only been run under `HILL_DRY` (`work_setup/start11/logs/trial_start_*.log`).

Marks: **[C]** the coordinator's (a TIMED job, an official row, the engine or kernel change, a launch); **[tree]**
made from a side's tree, so run it AGAIN after the tree changed; `H` is `/home/dev/local/hill11`; every command is
run from `H`. STATUS is as the setup agent left it (section 7 says when).

## 1. The checklist, in order

| # | what | command | GPU | status |
|---|------|---------|-----|--------|
| 1 | **[C]** (only if the kernel pass goes in) the pass in `llm/vm/tree` | `bash work_setup/start11/install_pair.sh --dry [PATCH]`, then `bash work_setup/start11/install_pair.sh --text FILE [PATCH]`; then every line it prints under WHAT HAS TO BE RUN AGAIN | none (a build on 26-31 when the patch has engine files) | NOT DONE (the coordinator's decision) |
| 2 | **[tree]** the skill text and profile page of the four sides, then the four briefs | `TMPDIR=/home/dev/local/hill11/work_setup/start11/tmp bash work_setup/start11/12_put_texts.sh` (or with `llm` / `seq2seq` alone) | none | done; again after 1 |
| 3 | **[C]** the engine's own words in `seq2seq/vm/README.md` | edit: replace the line `(NOT WRITTEN YET: the engine's text goes here before the start)` between `<!-- ENGINE TEXT: ... -->` and `<!-- END OF ENGINE TEXT -->`; keep the two markers | none | NOT DONE |
| 4 | **[C]** the step's time by kernel of each side's START state in `llm/tc/README.md` and `llm/vm/README.md` | edit: replace the line `(NOT WRITTEN YET: the table of the step's time by kernel goes here before the start)` between `<!-- KERNEL TIME TABLE: ... -->` and `<!-- END OF KERNEL TIME TABLE -->`; keep the two markers | the coordinator's measurement | NOT DONE |
| 5 | **[tree]** each start state passes its checks, all but the speed | `bash tools/checkstart.sh TASK SIDE --untimed` then `bash tools/checkstart.sh TASK SIDE --private none`, for `llm tc`, `llm vm`, `seq2seq tc`, `seq2seq vm`; look: `bash tools/checkstart.sh TASK SIDE --show` | CPU, 2 untimed jobs per side (`seq2seq`: up to 7 minutes each) | done for the four (5.2); AGAIN after 1 or any change of a tree or a `config.py` |
| 6 | **[C]** **[tree]** the speed check of each start state | `bash tools/checkstart.sh TASK SIDE --speed`, the same four | ONE TIMED JOB per side | NOT DONE |
| 7 | **[C]** eager's reference, both start rows, the start rows in `TASK/TASK.md`, per task | `bash tools/startrows.sh llm` and `bash tools/startrows.sh seq2seq` | TIMED | NOT DONE |
| 8 | **[tree]** the survey of a start state, when its state or compiler changed since `SIDE/as_written.txt` was made (step 13 says so) | `bash tools/surveystart.sh TASK SIDE` | one untimed job each, limit 600 s (`HILL_SURVEY_LIMIT`) | done for the four (5.3); again after 1 |
| 9 | the four briefs are what the tool writes | `python3 -I tools/mkprompts.py --check llm seq2seq` says `none`; else `python3 -I tools/mkprompts.py llm seq2seq` | none | done |
| 10 | the private directory is open (the preflight looks into it; `start.sh` closes it) | `chmod 700 /home/dev/local/hill11_private` | none | it is open |
| 11 | **NO UNTIMED GPU LANES OF ANYBODY ARE RUNNING**, nothing waits for the machine's lock | `bash machine/holders.sh` prints `free` (exit 0) | none | at the start |
| 12 | the queue is empty; nothing on the GPU | `python3 -I tools/gpuq.py status` says `empty`; `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader` prints nothing | none | at the start |
| 13 | everything the start needs, per task | `bash tools/preflight11.sh llm` and `bash tools/preflight11.sh seq2seq` each end with `CLEAN` (exit 0); they change nothing | none | NOT CLEAN: the lines left are the coordinator's steps (section 7) |
| 14 | **[C]** THE START, both tasks at one moment | `bash start.sh llm seq2seq` | none | NOT DONE |
| 15 | **[C]** the four arms launched at once, `llm/agents.json` and `seq2seq/agents.json` written, the watch started | section 3 | | NOT DONE |

Notes to the steps:

- **1.** `install_pair.sh` applies a patch of the form the pass's builder hands over (`diff -ruN` against the state
  `hill10/llm/vm/states/1205_112826_b0f21acf1b`; default `/home/dev/local/cfgloop/r29/pair/work/pair.patch`) to
  `llm/vm/tree`: `--dry` says what it touches and whether every hunk applies. For real it keeps every file as it was
  under `work_setup/start11/pair_before/STAMP/`, applies the tree's part, rebuilds the engine (`llm/vm/build_rs.sh`)
  or the crate of passes when their files changed, appends "ALSO INSTALLED" to `llm/vm/start_state.txt`, and puts
  `--text FILE` (the pass in its author's words) into the README's place between `<!-- KERNEL PASS TEXT` and
  `<!-- END OF KERNEL PASS TEXT -->`. THE CONFIGURATION'S PART (`hill_config.py`) is applied to `llm/vm/config.py`
  only when it applies there and the result does not call `host.huge_code()` (the call the reading refused);
  otherwise it is written to `pair_before/STAMP/hill_config.part.patch` and `config.py` and `start_config.py` are
  edited by hand (they stay the same file). Look at `diff work_setup/start11/pair_before/STAMP/config.py
  llm/vm/config.py` afterwards. Tried on a copy with made-up patches only (section 5): the real patch did not exist.
- **2.** The script writes torch.compile's `SKILL.md` and `PROF.md` from `work_setup/skill_tc/TASK/`, torch.vm's
  `PROF.md` from `work_setup/skill_vm/TASK/`, and torch.vm's `SKILL.md`, `reference/` and `examples/` as a copy of
  the package in the side's OWN tree (`tools/putskill.sh`; the names behind `--allow` are operators and fields the
  text cites in backticks, not examples: if the tree's text brings new ones, `putskill.sh` refuses and lists them).
  Then it writes the four briefs.
- **4.** The marked place is in both `llm` READMEs under "THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL".
  The preflight refuses a README that still says NOT WRITTEN YET.
- **5, 6.** `--untimed` runs the announced programs (CPU), `check TASK SIDE` (two untimed jobs: probe, decode) and
  the unannounced programs (CPU; the private directory must be open); `--speed` runs `check TASK SIDE --speed`
  alone and keeps the other verdicts for the same state and compiler. `--private none` records that this experiment
  has no private probes. A change of the tree or of `config.py` makes every verdict NOT CHECKED: run 5 and 6 again.
  The preflight asks the STOCK start states of `seq2seq` for their checks too (`startrows.sh` alone does not): every
  one must have been RUN; a check that then says no is a line `NOTE`, not `MISSING` (section 6). BOTH STOCK STATES
  ARE EXPECTED TO FAIL THE SPEED CHECK (5.2); for a side of `llm` a check that says no refuses the start. A script
  of `check seq2seq SIDE` has 420 s (`tasks.json`), and from an empty compile cache it can still be stopped there
  (`NOT JUDGED`, `announced` false in `--show`): run step 5 again, it goes on from the side's cache.
- **7.** `startrows.sh` takes eager's reference when `TASK/eager.json` is not there, then each side's start row
  (`measure --official`; the note is written by the tool: for `llm` the first line of `SIDE/start_state.txt`, for
  `seq2seq` "start: the stock configuration, the model as it is written"), then `tools/fill_start.py`. It refuses a
  side of `llm` whose checks (5 and 6) have not passed. The preflight wants rows and references of 6 December or
  later, ONE official row a side, and the tree and `config.py` unchanged since. Before the start `measure` has its
  long limits (900, 600 and 900 s; a take times all its blocks), so the limits of a climb (section 6) do not bear
  on a start row.
- **11.** The machine's lock is `/home/dev/local/hill10/machine/gpu_timed.lock` (the machine's other work takes it
  through `hill10/machine/gpu_shared.sh`; hill11's queue takes the same file). `machine/holders.sh` prints one line
  per holder and per waiter, or `free`.
- **13.** A line that cannot be made right can be accepted by name: `HILL_START_ACCEPT='REGEX' bash start.sh llm
  seq2seq` accepts the MISSING lines the expression matches, prints them loudly and records them in
  `work_after/start_TASK.txt`; every other line still refuses.

## 2. What `start.sh llm seq2seq` does

It refuses when a task of `tasks.json` that is set up and has not started is not named (two starts would give two
start moments and two chains after the deadline, which do not share the timing cores; `HILL_START_SUBSET=1` starts
the named tasks alone, loudly). It runs `tools/preflight11.sh` for every task and refuses unless all are clean (it
prints the lines that are not OK and writes nothing for any task). Then: closes the private directory (mode 000);
starts the queue's server if none runs; takes ONE moment and writes `TASK/tc/deadline` and `TASK/vm/deadline` (the
start + 10800 s) of both tasks, then `TASK/start_time` of both; keeps what the preflight said in
`work_after/start_TASK.txt`; arms ONE `tools/after.sh llm seq2seq` (`work_after/after_llm_seq2seq.out`;
`HILL_NO_AFTER=1`: not); prints the four briefs' paths, the four descriptions, the two `agents.json` lines and the
watch's command. It launches no agent. From `start_time` on, `measure --official` asks for a note that explains (80
characters), the short limits of a climb hold, and an official handed in behind `SIDE/deadline` is refused (proven
dry for both tasks: section 5).

## 3. The launch, `agents.json`, the watch

- The four arms, at the same moment, each with its brief as the whole prompt and exactly this description (the
  tools find a transcript by it):
  - `prompt_tc_llm.txt`, description `Hill-climb torch.compile on llm (run 11)`
  - `prompt_vm_llm.txt`, description `Hill-climb torch.vm on llm (run 11)`
  - `prompt_tc_seq2seq.txt`, description `Hill-climb torch.compile on seq2seq (run 11)`
  - `prompt_vm_seq2seq.txt`, description `Hill-climb torch.vm on seq2seq (run 11)`
- `llm/agents.json` and `seq2seq/agents.json`, written when the arms are launched (the preflight wants them absent
  before):

      {"tc": "ID OF THE tc ARM", "vm": "ID OF THE vm ARM", "subagents_dir": "DIRECTORY"}

  DIRECTORY holds `agent-ID.jsonl` and `agent-ID.meta.json`. This setup agent's own transcript is in
  `/home/dev/.claude/projects/-home-dev-local-d-pytorch/1998cc17-ef1b-46c5-a773-6457f15e47e5/subagents/`; that the
  arms' transcripts land there is INFERRED (they do if the same session launches them): `ls -t DIRECTORY | head`
  after the launch shows it. With `"subagents_dir"` alone the two arms of a task are found by their descriptions.
- What reads it: `python3 -I tools/tokens.py TASK [--json OUT]` and `python3 -I tools/audit.py TASK [--json OUT]
  [--all]`. NEW in the audit: the kind "other task" (a side that read or ran anything under the other task's
  directory, its own side's there too: RULES.md forbids it for `seq2seq` and for `llm` alike).
  `python3 -I tools/account.py` (who had the GPU and who waited for whom, from the queue's log) needs no `agents.json`.
- The watch: `(cd /home/dev/local/hill11 && mkdir -p work_watch && setsid nohup bash tools/watch_loop.sh llm seq2seq > work_watch/loop.out 2>&1 &)`.
  It looks every five minutes from cores 74-77 and EXITS with one line in `work_watch/loop.out` when something
  needs the experimenter that was not reported before, or when the deadline has passed and the queue is empty.
  Start it again after each exit. It reads the whole of the queue's log: waits of the setup's jobs (handed in
  before the start) are reported at its first look, once.

## 4. After the deadline: `tools/after.sh llm seq2seq`, ONE chain

Armed by `start.sh`; by hand, and again after any step that failed (a step whose results are there is not made
again): `(cd /home/dev/local/hill11 && setsid nohup bash tools/after.sh llm seq2seq > work_after/after_llm_seq2seq.out 2>&1 &)`;
`--from N` begins at step N; `--dry-run` prints every command. One line per step in `work_after/log.txt`, the last
is `chain ended`. DO NOT start one `after.sh` per task.

- How the two tasks do not take the GPU from each other's timed jobs (the brief's question; the ninth climb ran its
  pairs through one `after.sh TASK TASK` the same way): every GPU job of both tasks is a ticket of the ONE queue,
  where a timed job is alone on the GPU whichever task it is of and untimed jobs stand still meanwhile; and the two
  tasks are in the same step at the same time, so the CPU tests of one (step 2) never run beside a timing of the
  other (step 1). NEW: each task's untimed GPU workers have their own share of the timing cores
  (`tools/cores.py share`: 0-3 for `llm`, 4-7 for `seq2seq`, two workers of two cores each); in the ninth both
  tasks' workers sat on the same cores.
- step 0: waits for the deadline and an empty queue; per task **a TIMED measurement of eager** (`measure TASK eager
  --again` -> `TASK/eager_after.json`), `tools/audit.py`, `tools/tokens.py` -> `work_after/`.
- step 1, side by side, both tasks: the programs check, both parts, on every recorded state that changed the
  compiler (for `llm` every recorded state, since both sides start from a state; for `seq2seq` a state whose
  source, engine or options differ from stock), and the checks' timed and GPU jobs (`TASK/acc/run_all.sh --kinds
  timed,gpu --lanes 2 --gpu-cores SHARE`: per state `after` (TIMED), `decode`, `xcache`, `probe`; the GPU tests).
- step 2, side by side: the checks' CPU tests of both tasks (`run_all.sh --kinds cpu`, each task on its own twelve
  cores) and the unannounced programs on every recorded state (`hill11_private/run_states.py llm`, then
  `seq2seq`, then each once more with `--again --limit 900`).
- step 3: `TASK/acc/verdict.py` per task -> `TASK/acc/out/verdicts.json` and `work_after/verdict_TASK.txt`; the
  private directory is closed.
- THE CORRECTION carried in from the tenth (its long tests of a torch.vm state ran into their limits and left the
  last state pending; a class that exists only for CUDA showed as a loader error on the CPU): the longer test
  files of a state run ONE CLASS A PROCESS (`tools/class_tests.py`, called by `run_checks.py`): `test_vm.py`
  (CPU and, each class a queue job of its own, CUDA), `test_vm_modes.py`, `test_rust.py`, and `test_vm_gate.py` in
  twelve lists of classes. A class has 3,600 s on the CPU and 1,800 s with the GPU; a class that does not end is
  run once more and then recorded as "did not run to the end" for that class alone; a class the device does not
  have (`only_for="cuda"` under a CPU run) is NOT ASKED FOR. The verdict holds a state to a class only where the
  starting source ends and passes it; what it could not hold is listed under "not held".
- Cores: a task's CPU jobs run on its two sides' cores (`llm` 20-31, `seq2seq` 32-43); `run_states.py` and
  `after.sh`'s own commands on the "spare" entry of `cores.json` (8-13 and 14-19). If the machine's other work is
  on those at the deadline: `HILL_AFTER_SPARE="CORES CORES" bash start.sh llm seq2seq` (`start.sh` hands its
  environment to `after.sh`). `HILL_AFTER_JOBS` (6) and `HILL_AFTER_LANES` (2) set the programs check's processes
  and the GPU lanes per task.
- What was proven, and what was not: section 5. A ROW OF THE VERDICT THAT SAYS `(limit)` is a check's job that was
  stopped at its limit, not a state that fails: run the chain again (5.4).

## 5. What was proven before the start, and how to run it again

Every command from `H`, after `source work_setup/start11/env.sh` and, for a run that is the setup's own (not a
side's), `export HILL_CORES_JSON=/home/dev/local/hill11/work_setup/start11/cores_setup.json` (cores 80-87; without
it a command takes the climb's cores of `cores.json`). Logs: `work_setup/start11/logs/`. MEASURED means the named
command was run and its output read; nothing below is a TIMED job.

**5.1 The start, dry, both tasks.** `bash work_setup/start11/trial_start.sh` (`HILL_DRY`: no GPU, no torch, two
minutes; a root of its own under `work_dry/`). Run 4 (`logs/trial_start_4.log`, after the last change of
`measure.py`), MEASURED, each as designed:

- A. two empty tasks: 28 and 21 MISSING, `start.sh llm seq2seq` refuses and writes 0 of 6 files; `start.sh llm`
  alone refuses (seq2seq is set up and not named).
- B, C. the harness's own `measure` (dry) takes two eager references and four start rows; both preflights CLEAN.
- D. one thing broken at a time, each MISSING in its own task only, the start refused for BOTH tasks, nothing
  written: a changed tree file; a second official row; a placeholder in `TASK.md`; the private directory closed;
  a README whose marked place says NOT WRITTEN YET; a `start_state.txt` in the stock task; a module in the stock
  task's `reusable/`; a stock start state's speed check not run (null); a state start's (`llm/tc`) speed check
  that says no.
- D7c. the speed check of the STOCK `seq2seq/tc` says no: both CLEAN and the line `NOTE     seq2seq/tc: THE STOCK
  START STATE DOES NOT PASS ITS CHECKS: speed is false. ...` (section 6).
- E. `start.sh llm seq2seq`: both tasks get the SAME `start_time`, the four deadlines are the start + 10800, the
  (trial's) private directory is closed, the four briefs and descriptions are printed, a second start is refused.
- F. behind the start `measure --official` refuses a short note, takes a note that explains (the row's limits:
  450 / 90 / 300 s for `llm/tc`, 450 / 135 / 420 s for `seq2seq/vm`), and refuses behind the deadline.
- G. the watch on that started root (`tools/watch_pair.py llm seq2seq` through a directory of links, since the
  tool finds its root from its own place): a line per task and side, the queue's line, and `NEEDS THE
  EXPERIMENTER: llm/tc wrote nothing for 29 minutes; ...` for the dry root's four idle sides. `watch_loop.sh`
  itself (cores 74-77, a loop) was not run.

**5.2 Every start state passes its checks, all but the speed.** `bash tools/checkstart.sh TASK SIDE --untimed`
(`logs/checkstart_*_untimed_*.log`), MEASURED:

| side | announced programs | probes | decode | unannounced programs |
|------|--------------------|--------|--------|----------------------|
| `llm/tc` (the tenth's state 1e6dcf9da9) | 91 of 91 | every probe followed | right | 124 of 124 |
| `llm/vm` (the tenth's state b0f21acf1b without `host.huge_code()`) | 91 of 91 | every probe followed | right (1,997 of 2,016 tokens eager's, the others allowed; perplexity 34.151 against 34.101) | 124 of 124 |
| `seq2seq/tc` (stock) | 91 of 91 | 18 of 18, on the SECOND run (the first was stopped at 300 s from an empty compile cache) | all six settings right | 124 of 124 |
| `seq2seq/vm` (stock, the pull request head's engine) | 91 of 91 | 18 of 18 | all six settings right | 124 of 124 |

`--private none` is recorded for the four. `speed` is null in the four `start_checks.json`: step 6. Looks at what
step 6 will say (untimed, a shared GPU: NOT verdicts): `llm/vm`'s start state, `acc/after.py` alone on four free
cores: 8,327 tokens/s at first, then 100%, 100%, 100% and 97% of it (the state's own check in the tenth's chain:
100, 100, 100, 97); both STOCK states of `seq2seq` FAIL check 4 as they are (`acc/after.py` as an untimed job on
the side's own cache: torch.compile 34% on batches of 5 prompts, the other five lines 99 to 107%, 3 min 50 s of
GPU time; torch.vm 67%, 29% and 56% on the three sets of batches not seen, the other three 99%, 4 min 13 s; the
builder's looks, in `seq2seq/TASK.md`, said the same). `llm/tc`'s was not looked at.

**5.3 The surveys** (`bash tools/surveystart.sh TASK SIDE`, one untimed job each), MEASURED: `llm/tc/as_written.txt`
3 lines, `llm/vm` 283 lines, `seq2seq/tc` 28 lines (13 frames compiled in 80 calls, 10 recompiles, 2 graph breaks),
`seq2seq/vm` 5,324 lines (13 regions with 1 to 96 variants each). The profile pages' commands were tried on the
start states (`llm/vm`, `seq2seq/tc` PART 1, `seq2seq/vm`): each page says what was run.

**5.4 The chain after the deadline.**

- `HILL_AFTER_ROOT=$H/work_setup/start11/after_dry_1 bash tools/after.sh llm seq2seq --dry-run`
  (`logs/after_dry_1.log`): every command of the four steps for both tasks, nothing run.
- The test part with every kind of job, on made-up trees: `bash work_setup/start11/trial_tests.sh NAME`
  (`logs/trial_tests_1.log`; 65 jobs, 2 min 11 s): EVERY ROW AS EXPECTED: a state is struck by a test that fails
  with its defect, by the gate's test of one list, and by a class that "did not run to the end" with its defect;
  it is NOT held to a test that fails on the starting source too, to a class that does not end there, or to a
  test of a class that did not end there (the row lists those as `not_held`).
- THE WHOLE CHAIN FOR BOTH TASKS, `tools/after.sh llm seq2seq --no-wait` on scratch task directories with
  fabricated recorded states of the four sides' REAL trees: `HILL_TRIAL_NARROW=1 HILL_TRIAL_JOBS=1 bash
  work_setup/start11/trial_after.sh NAME` (about 45 minutes; `mk_after_trial.py` says which states, and what each
  row must come to: `NAME/EXPECT.json`). What differs from the real chain: `--no-wait`; a fabricated
  `eager_after.json` (step 0 takes NO timed measurement of eager); every GPU job is an UNTIMED job of 300 s at
  most, one of a task at a time, so check 4's speed is taken beside other work and A TRIAL DOES NOT JUDGE IT; two
  to four cores a task.
  Run 2 (`logs/trial_after_2.log`, root `work_setup/start11/after_trial_2`, 48 minutes for the chain and its
  second run), MEASURED: `TRIAL: EVERY ROW AS EXPECTED (3 of them but for speed lines, which a trial does not
  judge)`. `llm`: the two rows with `error_on_recompile` planted fail (the probes that make a guard fail raise),
  the right torch.vm row passes checks 1 to 3 (one speed line at 84%: the trial's shared cores), the row the
  harness does not count is refused. `seq2seq`: the two
  STOCK rows pass checks 1, 2 and 3 and fail speed lines that are the stock configurations' own (5.2), the planted
  row fails ("the check does not run on this state"), the uncounted row is refused. The unannounced programs: 124
  right on every right state, 112 WRONG on the planted ones, both runs. The second `after.sh` made again only what
  had left no result. Run 1 (`logs/trial_after_1.log`) is the same for `llm` alone (the trial's maker had left
  `seq2seq`'s task modules out; the chain went through its four steps all the same).
  WORTH KNOWING FOR THE REAL CHAIN: in run 2 the first `after` job of `seq2seq`'s stock torch.compile row was
  STOPPED at the trial's 300 s (an empty cache of the state's own), and the verdict of that run said `fail  the
  speed afterwards: the check does not run on this state (... status 124 (limit))`: A JOB STOPPED AT ITS LIMIT
  READS AS A FAIL OF THE STATE. The real limits are 900 s (`after`) and 1,500 s (the others); if a row of
  `work_after/verdict_TASK.txt` says `(limit)`, run `tools/after.sh llm seq2seq` again: it goes on from the
  state's cache, as the trial's second run did.
- THE REAL TEST FILES of `llm/vm/tree`, one class a process, as the chain's worker runs them (the tenth's long
  tests ran into their limits): `bash work_setup/start11/class_trial/llm_vm_real.sh CORES JOB...` (CPU, two cores
  a lane, the chain's own command and limits: 3,600 s a class), results in `class_trial/llm_vm_real/`:
  MEASURED, 12 OF THE 14 JOBS RUN TO THEIR END (`python3 -I work_setup/start11/class_trial/class_summary.py`):
  `test_vm.py` 41 classes, 604 tests, 2,161 s of one lane; `test_vm_modes.py` 36 classes, 1,022 tests, 5,655 s;
  `test_vm_gate.py` lists 1 to 10 of 12: 150 classes, 4,578 tests, 1,012 to 3,581 s a list. In all 227 classes,
  6,204 tests: NOTHING FAILED, NO CLASS DID NOT END; the longest class took 1,927 s (`TestVmCallsShadow`), the next
  1,231 s, of the 3,600 s a class has. NOT DONE: lists 11 and 12 were STOPPED AT THE HAND-OVER (the coordinator
  was about to change the tree): 8 of their 32 classes had ended, all OK; the other 24 were not run. To run them on
  the tree as it then is: `bash work_setup/start11/class_trial/llm_vm_real.sh CORES gate:11 gate:12` (CORES: two free cores)
  after `rm -r work_setup/start11/class_trial/llm_vm_real/test_vm_gate_s1[12].*` (up to an hour of one lane each).
  THE TREE THESE RAN ON HAS NO KERNEL PASS: after step 1 they say nothing about the files the pass changes.
- torch.compile's test jobs as the chain runs them, on the start trees (they had never run on this machine),
  MEASURED: `test/dynamo/test_modules.py` 211 tests OK, 39 s; `test/dynamo/test_misc.py` 1,001 tests, 99 s, 1
  error (`test_pybind11_enum_conversion`: it builds a C++ extension; it fails on every source of this build, so no
  state is held to it); Inductor's GPU tests, pattern by pattern as untimed jobs: `llm`'s seven patterns 47 tests in
  110 s (1 error on every source: `test_scaled_dot_product_efficient_attention_cuda`, the build's), `seq2seq`'s
  four more (argmax, matmul, relu, where) 23 tests OK, 2 skipped: about 260 s for seq2seq's nine, and the chain's
  one job has 1,500 s.

**5.5 `install_pair.sh`** on a COPY of `llm/vm` (`HILL_PAIR_SIDE=work_setup/start11/pair_trial/vm`) with MADE-UP
patches of the form the pass's builder hands over, MEASURED: `--dry` names the files and says every hunk applies;
for real the tree's part is in, `config.py` and `start_config.py` are the start configuration with the patch's
line, `start_state.txt` says ALSO INSTALLED, the README's marked place has `--text`'s lines, `AGAIN.txt` lists what
to run again; a second run refuses; a patch at the `huge_code` line is NOT installed and said so. NOT TRIED: the
real patch (it did not exist), a patch with files under `engine/` or `rust/` (the script then builds on 26-31), a
patch that deletes a file.

**5.6 How long the jobs of an official measurement are on `seq2seq`.** A take (the scratch driver
`/home/dev/local/cfgloop/r31/setup/take_look/driver.py` is `measure.py`'s end of the gate for one process of
`bench.py --phase timed`, as an untimed job), MEASURED on the stock torch.compile state: takes of 23.0 to 23.8 s
(settling 8 s, then two blocks of 8 calls in each form) at 1,019 to 1,047 new tokens/s, and of 28.9 and 29.1 s
when a third block is needed (seen with the box at 6.4 s; with the real 6.0 s it is needed from 1,047 new tokens/s
up, a call of 0.375 s or less), each behind an idle context of 1.5 s. Three of the first are 76 s, three of the
second 91 s: more than the 90 s every other task has. On the stock torch.vm state: 26.4 and 26.5 s (two blocks) at
851 to 858 new tokens/s, 84 s for three. With the changed `bench.py` a take says `settled` None (it
said False, for which `measure` prints NOT STEADY). The third job (`bench.py --phase checks --probes` as an
untimed job with the climb's own 300 s) on the same state: 4 min 41 s of GPU time, everything right (the
builder's looks: 254 s, and 223 s under torch.vm). Section 6 says what was changed for both.

**5.7 What none of this shows.** NOTHING TIMED WAS RUN: no eager reference, no start row, no speed check
(`check --speed`), no `measure` of `seq2seq`'s real `bench.py` through the queue (prepare, timed place, checks
job: only the dry form and the take's length above), no `after` as a timed job, not step 0's eager. The chain's
trial ran `after.sh`'s real commands but with the trial's GPU wrappers and limits. No agent was launched: that an
arm follows its brief (the long survey's "do not read it through"; "the first thing to look at is the step's time
by kernel") is not shown. The rebuilt engine library of `llm/vm/tree` (built here from the state's own source: same
`size`, not byte-equal) has not been timed against the state's own.

## 6. What is new against the tenth climb, and what does not work

**New** (each with its reason in NOTES.txt):

- TWO TASKS, ONE START, ONE CHAIN. `start.sh llm seq2seq` (one moment; a task that is set up and not named
  refuses the start), `tools/preflight11.sh TASK` (per task, by the kind of start: `tasks.json`, `"start"`),
  `tools/after.sh llm seq2seq` (one chain; each task's untimed GPU workers on its own share of the timing cores).
  Four briefs (`tools/mkprompts.py llm seq2seq`; it stops when one of its rule sentences is not RULES.md's).
- `llm` STARTS FROM A STATE WITHOUT WHAT ITS READING REFUSED. `llm/tc/tree` is the build's stock torch with the
  tenth's state 1e6dcf9da9 put in by `tools/putstart.sh`; `llm/vm/tree` is a COPY of the tenth's state b0f21acf1b
  (engine and library changes) with the engine library BUILT HERE from the tree's own crate, and a configuration
  that is the state's without `host.huge_code()`. Both READMEs quote what the reading refused, the rule, and have
  the marked place for the step's time by kernel (step 4).
- `seq2seq` IS NEW AND STARTS STOCK: no `start_state.txt`, an empty `reusable/`, `prior/` with the side's own
  earlier published TEXT only. The model (t5-small) was FETCHED FROM THE HUB into `H/dl/t5-small` (it was not on
  the machine; the brief did not name a download). `seq2seq/vm/tree` is the pull request head's package and
  engine (05f24e59a11); the tc trees are the BUILD'S stock torch (18d3510f602: the checkout has moved on since the
  build, so the 16 files under `torch/vm` and `torch/_rust_inductor` are put back as the build has them).
- A STOCK START STATE IS NOT HELD TO PASS ITS CHECKS, only to have had every one RUN: a check that says no is a
  line `NOTE` in the preflight and in what `start.sh` prints (both stock configurations fail check 4, the speed on
  batches not seen: `seq2seq/TASK.md` says it). `llm`'s states are held to PASSED. (The coordinator's decision.)
- LIMITS OF `seq2seq` in `tasks.json`: `"check_limit_s": 420` (the coordinator's: the two scripts of `check`);
  `"timed_limit_s": 135`, `"take_needs_s": 30` and `"checks_limit_s": 420` (THE SETUP AGENT'S, section 5.6, read
  by `measure.py` in a climb; `llm` has none of them and keeps 90, 20 and 300). Why: a call of the program as
  written takes 0.37 s and a timed form is at least two blocks of 8 calls, so one process's take is 23 s, and 29 s
  from eager's speed to about 8% over it, which is where torch.compile's side starts: three of those did not fit
  the 90 s, while a SLOWER state's did; and the third job of the stock torch.compile state took 281 of its 300 s.
  RULES.md ("Measuring") and `seq2seq/TASK.md` say 135 and 420 s. TO TAKE THEM BACK: the text at the top of
  `work_setup/start11/13_timed_limit.py` (delete the three keys, copy two files back, `mktask.sh seq2seq`).
- `seq2seq/bench.py` says `settled` None where the 8 s of settling end before the sixteen batches came round twice
  (a call over 0.25 s): it said False, and `measure` would have printed NOT STEADY under every official row.
- THE CHAIN'S TESTS RUN ONE CLASS A PROCESS (`tools/class_tests.py`; section 4). `tools/checkstart.sh` has
  `--untimed` and `--speed` (its timed job apart); `tools/surveystart.sh`; `tools/audit.py` has the kind "other
  task"; `check` says NOT JUDGED for a script that was stopped (it said "every probe followed"); a vm tree's links
  under `torch/_rust` lead into its OWN crate (the tenth's led into the checkout).
- THE MACHINE'S LOCK IS THE TENTH'S FILE, `/home/dev/local/hill10/machine/gpu_timed.lock`: the machine's other work
  takes it there, so hill11's queue and `machine/*.sh` do too.

**What does not work, or is weak:**

- `check seq2seq SIDE` FROM AN EMPTY COMPILE CACHE can be stopped at its limit and then says NOT JUDGED (the
  first call of the stock torch.compile configuration alone takes 2 min 25 s there); the second run goes on from
  the cache. Under the 420 s it now has, no `check` was run (a job over my five minutes).
- `check seq2seq SIDE --speed` (ONE TIMED JOB of 300 s, `check.py`'s own constant, NOT changed: its limit is time
  alone on the GPU). Its script took 3 min 50 s (torch.compile) and 4 min 13 s (torch.vm) on the stock states as
  untimed jobs with a filled cache (the builder's looks: 3 min 53 s and 4 min 06 s): a state that compiles more
  is stopped there, and `speed` stays null. IF STEP 6 IS STOPPED, RUN IT AGAIN (the side's cache keeps what was
  compiled; my looks have filled it for the stock states).
- THE STOCK STATES OF `seq2seq` FAIL CHECK 4, so in the chain's verdict a side's start row there is a row that
  fails, and "best passing every check" stays 0 until the side records a state that passes: `TASK.md` tells the
  sides; the report has to say it.
- Check 3 of `seq2seq` (the same cache, other weights) has no negative control: no configuration that fails it
  was made (the builder's note).
- `seq2seq/vm/as_written.txt` is 5,324 lines (497 KB) against torch.compile's 28: the vm brief says to search
  it, not to read it through. Whether an arm does is not shown; a side that reads it pays some 125,000 tokens.
- `prior/` of a `seq2seq` side is text, but text carries code (a published configuration of 300 lines is code).
- After the deadline `after.sh`'s own commands and the private runner take the "spare" cores 8-19: if the
  machine's other work sits there, give `HILL_AFTER_SPARE` to `start.sh` (section 4).
- The queue's log and each side's `gpu.log` and `out/` hold the SETUP's untimed jobs from before the start (as the
  tenth's did): the audit counts from `start_time`; the watch reports their waits once, at its first look.
- `install_pair.sh` has not seen the real patch (5.5); `"subagents_dir"` in `agents.json` is inferred (section 3).
- In the dry form `measure` runs `tools/dry_bench.py`: the gate, the three jobs and the limits are proven dry,
  `seq2seq/bench.py` itself only in untimed looks (the builder's, and 5.6).

## 7. Status when the setup agent stopped

6 December 2026, 04:18 UTC (the coordinator asked for the hand-over; what was not finished is NOT DONE below).

| step | status |
|------|--------|
| 1 the kernel pass | NOT DONE (the coordinator: it goes in); the script is tried on made-up patches only (5.5) |
| 2 skill texts, profile pages, briefs | done; again after 1 |
| 3 the engine's text in `seq2seq/vm/README.md` | NOT DONE (the coordinator's text) |
| 4 the kernel time tables in `llm/tc/README.md` and `llm/vm/README.md` | NOT DONE (the coordinator's measurement) |
| 5 the checks of the four start states, all but the speed | done (5.2); `--private none` recorded for the four; `llm vm` AGAIN after 1 |
| 6 the speed checks | NOT DONE: four TIMED jobs |
| 7 eager's references, the start rows | NOT DONE: TIMED |
| 8 the surveys | done for the four; `llm vm` again after 1 |
| 9 the briefs | `python3 -I tools/mkprompts.py --check llm seq2seq`: none differ |
| 10 the private directory | open (mode 700) |
| 11, 12 the lock and the queue | to be looked at when the start is made |
| 13 the preflights | NOT CLEAN: the lines below |
| 14, 15 the start, the launch | NOT DONE |

What `bash tools/preflight11.sh llm` and `bash tools/preflight11.sh seq2seq` say is MISSING (run 04:18 UTC; `seq2seq`'s also had one line of the moment: a `ps` at 100% on core 99):

- `llm` (9): the step's time by kernel in its marked place and "no place left that says NOT WRITTEN YET", for
  `llm/tc/README.md` and for `llm/vm/README.md` (4 lines: step 4); the start state passed its checks: `speed is
  null`, for `tc` and for `vm` (2: step 6); ONE official row, the start row, for `tc` and for `vm` (2: step 7);
  `llm/eager.json` (1: step 7).
- `seq2seq` (7): the engine's text in its marked place and "no place left that says NOT WRITTEN YET" for
  `seq2seq/vm/README.md` (2: step 3); the start state's checks: `speed is null`, for `tc` and for `vm` (2: step
  6; once run they are expected to say no, which is a `NOTE`); ONE official row for `tc` and for `vm` (2: step
  7); `seq2seq/eager.json` (1: step 7).

The shortest way from here, in order (from `H`; every line of it is the coordinator's):

    # the kernel pass: step 1 (--dry first), then every line it prints under WHAT HAS TO BE RUN AGAIN (for llm vm:
    # step 2 with `llm`, step 5 with --untimed and --private none, step 8), and look at config.py's diff (note to step 1)
    # the three marked places: llm/tc/README.md, llm/vm/README.md (step 4), seq2seq/vm/README.md (step 3)
    bash tools/checkstart.sh llm tc --speed          # ONE TIMED JOB each; these two have to say PASSED
    bash tools/checkstart.sh llm vm --speed
    bash tools/checkstart.sh seq2seq tc --speed      # these two are expected to say no (a NOTE in the preflight);
    bash tools/checkstart.sh seq2seq vm --speed      # about 4 of their 5 minutes: if one is STOPPED, run it again
    bash tools/startrows.sh llm                      # TIMED: eager's reference, both start rows, TASK.md's rows
    bash tools/startrows.sh seq2seq
    python3 -I tools/mkprompts.py --check llm seq2seq        # `none`, or write them again without --check
    bash machine/holders.sh; python3 -I tools/gpuq.py status
    bash tools/preflight11.sh llm; bash tools/preflight11.sh seq2seq      # CLEAN, CLEAN (and seq2seq's two NOTE lines)
    bash start.sh llm seq2seq
    # launch the four arms (section 3), write llm/agents.json and seq2seq/agents.json, start the watch

What runs of the setup agent's: NOTHING but the queue's server (pid 910496, started as `start.sh` starts it, under
the default `cores.json`; the queue is empty). No process of the setup's is in `llm/vm/tree` or any other tree
(the two class lanes still running there were stopped by pid at 04:18), no job in the queue, the machine's lock
is free (`bash machine/holders.sh`: `free`), the private directory is at mode 700. NOT DONE by the setup agent,
besides the coordinator's own steps: lists 11 and 12 of the real `test_vm_gate.py` run (5.4).
