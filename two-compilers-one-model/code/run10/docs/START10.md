# START10: the tenth climb (task `llm`), from "engine change installed" to "both arms launched"

Written 5 December 2026 by the setup agent. Details, every changed tool and every slip: `work_setup/start10/NOTES.txt`;
every changed paragraph of a text, old against new: `work_setup/start10/TEXTS.diff`. Nothing here starts the climb:
`start.sh llm` does, and it has only been run under `HILL_DRY` (`work_setup/start10/logs/trial_start_2.log`).

Marks: **[C]** the coordinator's (a TIMED job, an official row, the engine, a launch); **[tree]** made from a side's
tree, so run it AGAIN after the tree changed; `H` is `/home/dev/local/hill10`; every command is run from `H`.

## 1. The checklist, in order

| # | what | command | GPU |
|---|------|---------|-----|
| 1 | **[C]** the engine change ("run ahead") is in `llm/vm/tree` and `llm/vm/tree/engine` | (the coordinator's) | |
| 2 | **[tree]** torch.vm's skill text is the copy of the package in the tree | `HILL_SKILL_ONLY=vm HILL_SKILL_VM=/home/dev/local/hill10/llm/vm/tree/torch/vm bash tools/putskill.sh --allow __eq__,__getattr__,__hash__,asked,collapsed,compiled,constants,geqrf,in_pieces,own_graphs,ranges,remembered,said,tensor_split,whole_graphs llm` | none |
| 3 | **[C]** the engine's own words about the keyword, in torch.vm's README | edit `llm/vm/README.md`: replace the line `(NOT WRITTEN YET: the engine's text goes here before the start)` between `<!-- ENGINE TEXT: ... -->` and `<!-- END OF ENGINE TEXT -->`; keep the two markers | none |
| 4 | torch.compile's skill text and profile page, from their sources `work_setup/skill_tc/SKILL.md` and `PROF.md` (then both briefs) | `bash work_setup/start10/put_tc_texts.sh` | none |
| 5 | (only to take eager's reference anew) what is left of earlier rows is set aside: `llm/eager.json` (4 December, 238 / 239), each side's `out/` | `python3 -I tools/retire_startrows.py --to before_start10 llm` | none |
| 6 | **[C]** **[tree]** each side's start state passes its checks | `bash tools/checkstart.sh llm vm` and `bash tools/checkstart.sh llm tc`, then for each `bash tools/checkstart.sh llm SIDE --private none`; look: `bash tools/checkstart.sh llm SIDE --show` | CPU, 2 untimed jobs, ONE TIMED job per side |
| 7 | **[C]** eager's reference (when `llm/eager.json` is not there), both start rows, the start rows in `llm/TASK.md` | `bash tools/startrows.sh llm` | TIMED |
| 8 | **[tree]** the survey of a start state, when its state or compiler changed since `SIDE/as_written.txt` was made (step 14 says so) | `bash work_setup/start10/survey.sh llm vm` (and `llm tc`) | one untimed job each, limit 600 s |
| 9 | the two briefs | `python3 -I tools/mkprompts.py llm` | none |
| 10 | (the record) the changed paragraphs once more | `python3 -I work_setup/start10/mk_texts_diff.py` | none |
| 11 | the private directory is open (the preflight looks into it; `start.sh` closes it) | `chmod 700 /home/dev/local/hill10_private` | none |
| 12 | **NO UNTIMED GPU LANES OF ANYBODY ARE RUNNING**, nothing waits for the machine's lock | `bash machine/holders.sh` prints `free` (exit 0) | none |
| 13 | the queue is empty; nothing on the GPU | `python3 -I tools/gpuq.py status` says `empty`; `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader` prints nothing | none |
| 14 | everything the start needs | `bash tools/preflight10.sh llm` ends with `preflight10: llm: CLEAN` (exit 0); it changes nothing | none |
| 15 | **[C]** THE START | `bash start.sh llm` | none |
| 16 | **[C]** both arms launched at once, `llm/agents.json` written, the watch started | section 3 | |

Notes to the steps:

- **2.** The fifteen names behind `--allow` are not examples of the package: they are operators, fields and special
  methods the text cites in backticks, which `putskill.sh`'s rule (a cited name with no file under `examples/`)
  takes for examples. If the engine's text brings new ones, `putskill.sh` refuses and lists them: look each up in
  the text, then add it. It writes `llm/vm/SKILL.md`, `reference/`, `examples/`, `skill_source.txt` (checksums of
  the tree's files: the preflight compares them with the tree as it is).
- **4.** Until both sources exist the script installs nothing and says which is MISSING. `PROF.md` is installed as
  an unchanged copy (as torch.vm's is a plain file): if the page names a file under `H` that is not there, the
  script and the preflight both say so (a profile that needs a hook or modules beside the text is not installed by
  copying the text).
- **5.** `tools/startrows.sh` does not take eager's reference again while `llm/eager.json` is there. The retire
  tool also moves each side's `log.jsonl`, `states/`, `out/` and `tree/.git` aside (today: only `out/` and
  `eager.json` exist), so run it BEFORE step 6, whose results are written into `out/`.
- **6.** `checkstart.sh` runs the announced programs (CPU), then `check llm SIDE` (two untimed jobs), then
  `check llm SIDE --speed` (ONE TIMED JOB: the coordinator's), then the unannounced programs (CPU) when the private
  directory is open. `--private none` records that the private probes were lost with the ninth climb's machine
  (nobody can say yes or no); `startrows.sh` and `fill_start.py` then ask the other four. A change of the tree
  (step 1) makes an earlier result NOT CHECKED: run it again. Before the engine change, on 5 December: torch.vm's
  start state passed the announced programs (91 right), the unannounced programs (124 right) and `check llm vm`
  ("every probe followed", both decodes right); its speed check was not run by me.
- **7.** The start row's note is written by the tool ("start: the side's final state of the ninth climb, as far as
  it could be brought back on this machine (...)"). `measure --official` makes each tree's repository with ONE
  commit: the preflight wants exactly that, and the tree and `config.py` unchanged since.
- **12.** On 5 December timed jobs and queue jobs waited 5 to 16 minutes for the machine's lock while test lanes
  of other work held it shared (`flock -s ... python test/test_vm_gate.py ...`, limit 2400 s each) and a timed job
  outside the queue waited behind them. `machine/holders.sh` prints one line per holder and per waiter (from the
  process table and `machine/gpu_want/`), or `free`. The preflight has the same line, and three more for the
  machine: nothing busy on cores 0-7, 20-31 or their hyperthreads, no process on the GPU, no throttling in 2 s.
- **14.** A line that cannot be made right (other work of the machine on the GPU that the coordinator accepts) can
  be accepted by name: `HILL_START_ACCEPT='REGEX' bash start.sh llm` accepts the MISSING lines the expression
  matches, prints them loudly and records them in `work_after/start_llm.txt`; every other line still refuses.

## 2. What `start.sh llm` does

Refuses unless the preflight is clean (it prints the lines that are not OK and writes nothing). Then: closes the
private directory (mode 000); starts the queue's server if none runs; writes `llm/tc/deadline` and
`llm/vm/deadline` (the start + 10800 s), then `llm/start_time`; keeps what the preflight said in
`work_after/start_llm.txt`; arms `tools/after.sh llm` (`work_after/after_llm.out`; `HILL_NO_AFTER=1`: not); prints
the two briefs' paths, the two descriptions, the `agents.json` line and the watch's command. It launches no agent.
From `start_time` on, `measure --official` asks for a note that explains (80 characters), the short limits of a
climb hold, and an official handed in behind `SIDE/deadline` is refused (proven dry: trial_start_2.log, part F).

## 3. The launch, `llm/agents.json`, the watch

- The two arms, at the same moment, each with its brief as the whole prompt and exactly this description (the
  tools find a transcript by it):
  - side tc: `prompt_tc_llm.txt`, description `Hill-climb torch.compile on llm (run 10)`
  - side vm: `prompt_vm_llm.txt`, description `Hill-climb torch.vm on llm (run 10)`
- `llm/agents.json`, written when both are launched (the preflight wants it absent before):

      {"tc": "ID OF THE tc ARM", "vm": "ID OF THE vm ARM", "subagents_dir": "DIRECTORY"}

  DIRECTORY holds `agent-ID.jsonl` and `agent-ID.meta.json` (the description is in the latter). On this machine
  this setup agent's own transcript is in
  `/home/dev/.claude/projects/-home-dev-local-d-pytorch/1998cc17-ef1b-46c5-a773-6457f15e47e5/subagents/`; that the
  arms' transcripts land in the same directory is INFERRED (they do if the same session launches them), not
  verified: `ls -t DIRECTORY | head` after the launch shows it. With `"subagents_dir"` alone the two are found by
  their descriptions (`grep -l '(run 10)' DIRECTORY/agent-*.meta.json`); `HILL_SUBAGENTS=DIRECTORY` does the same
  without the file.
- What reads it: `python3 -I tools/tokens.py llm [--json OUT]` (per official row: minutes since the start, tokens
  spent until its hand-in) and `python3 -I tools/audit.py llm [--json OUT] [--all]` (what a side did that the
  rules do not allow: the other side's files, earlier climbs, the private directory, setup files, GPU work outside
  `run`, kills, git). Both can be run at any time during the climb; `after.sh` runs both at the deadline.
  `python3 -I tools/account.py` (who had the GPU during the climb and who waited for whom, from the queue's log)
  needs no `agents.json` (section 6).
- The watch: `(cd /home/dev/local/hill10 && mkdir -p work_watch && setsid nohup bash tools/watch_loop.sh llm > work_watch/loop.out 2>&1 &)`.
  It looks every five minutes (`tools/watch_pair.py llm`, from cores 74-77) and EXITS with one line in
  `work_watch/loop.out` when something needs the experimenter that was not reported before (a side idle for 20
  minutes, a wait over its bound, a disturbed row, an official that does not count, something busy on the timing
  cores' hyperthreads), or when the deadline has passed and the queue is empty. Start it again after each exit.
  Every look is in `work_watch/history.txt`, the last in `last.txt`. A single look by hand:
  `python3 -I tools/watch_pair.py llm`. It reads the whole of the queue's log: waits of jobs handed in before the
  start are reported at its first look (once: `work_watch/seen.txt` remembers them).

## 4. After the deadline: `tools/after.sh llm`

Armed by `start.sh`; by hand, and again after any step that failed (a step whose results are there is not made
again): `(cd /home/dev/local/hill10 && setsid nohup bash tools/after.sh llm > work_after/after_llm.out 2>&1 &)`;
`--from N` begins at step N; `--dry-run` prints every command. One line per step in `work_after/log.txt`, the
last is `chain ended`.

- step 0: waits for the deadline and an empty queue; **a TIMED measurement of eager** (`measure llm eager --again`
  -> `llm/eager_after.json`; not taken when the file is there); `tools/audit.py`, `tools/tokens.py` -> `work_after/`.
- step 1, side by side: the programs check, both parts, on every recorded state that changed the compiler
  (`tools/programs/states.py llm --private ...` -> `llm/acc/out/programs_NAME.json`; in this climb that is every
  recorded state, because both sides start from a state that is not the stock one), and the checks' timed and GPU
  jobs (`llm/acc/run_all.sh --kinds timed,gpu --lanes 2`: per state `after` (TIMED), `decode`, `xcache`, `probe`).
- step 2, side by side: the checks' CPU jobs (`run_all.sh --kinds cpu`: the side's tests for a state that changed
  the compiler's source) and the unannounced programs alone on EVERY recorded state that has a tree, rows the
  harness did not count too (`/home/dev/local/hill10_private/run_states.py llm`, then once more with `--again
  --limit 900` for every state with a WRONG or undetermined program: WRONG both times, or once).
- step 3: `llm/acc/verdict.py` -> `llm/acc/out/verdicts.json` and `work_after/verdict_llm.txt`; the private
  directory is closed.
- Cores: the checks' CPU jobs run on the two sides' cores (20-31); `run_states.py`'s processes and `after.sh`'s
  own commands on the cores of a task that is not climbing (`cores.json`: yolov3's 8-13 and 14-19). If the
  machine's other work is on those at the deadline, name others when the chain is armed:
  `HILL_AFTER_SPARE="CORES CORES" bash start.sh llm` (`start.sh` hands its environment to `after.sh`).
  `HILL_AFTER_JOBS` (6) and `HILL_AFTER_LANES` (2) set the programs check's processes and the GPU lanes.
- What was proven, and what was not: section 5.

## 5. What was proven before the start, and how to run it again

| what | how | log |
|------|-----|-----|
| `preflight10.sh` and `start.sh` | under `HILL_DRY`, a root of its own under `work_dry/`: an empty task (24 MISSING, refused, nothing written), a prepared one (CLEAN), four things broken one at a time (each its MISSING line, each refused), the start (start_time, deadlines = start + 10800, private directory closed, a second start refused), what reads the start (`measure --official`: short note refused, climb limits, refused behind the deadline) | `bash work_setup/start10/trial_start.sh` -> `work_setup/start10/logs/trial_start_2.log` (run again after the last change of both tools) |
| side tc's item 5 (`tc_side.sh`) | three trials on copies before the real run | `work_setup/start10/trial_tc*/`, `logs/tc_side_real_1.log` |
| torch.vm's profile page | one untimed job, limit 300 s, on the start state | `work_setup/start10/logs/prof_try_1.*`, `prof_try/prof.md` |
| `tools/after.sh llm`, steps 0 to 3 | on a scratch task directory with fabricated recorded states made from the two real trees: see below | `bash work_setup/start10/trial_after.sh NAME` -> `work_setup/start10/logs/trial_after_1.log` |

**The chain's trial** (5 December, 02:47:37 to 03:06:25 UTC, 19 minutes; `after.sh` ended with status 0 and
`chain ended`). The scratch task directory `work_setup/start10/after_trial_1/llm` (made by
`work_setup/start10/mk_after_trial.py`) had four FABRICATED official rows; each state is a copy of a side's real
tree with a configuration, laid out as `measure --official` lays a recorded state out:

| row | what it is | the verdict (`llm/acc/out/verdicts.json`) | unannounced programs (`run_states.py`) |
|-----|------------|-------------------------------------------|----------------------------------------|
| `vm_00` | RIGHT: torch.vm's start state (its tree, `start_config.py`) | **pass**: 1 decode, 2 probes, 3 cache, 4 speed, programs (215 right) | 124 right |
| `tc_00` | WRONG: torch.compile's start state with `torch._dynamo.config.error_on_recompile = True` planted in its configuration | **fail**: check 2 (four probes raise RecompileError), check 4 (the speed after `train()` and `eval()`: the same error), the programs check (193 of 215 WRONG); checks 1 and 3 pass | 12 right, 112 WRONG; once more: WRONG both times 112 |
| `tc_01` | the same tree as `tc_00` once more | **fail** (= `tc_00`: checked once) | `tc_00`'s result |
| `vm_01` | a row the harness did not count | **refused**: not checked | 124 right |

What ran: step 0 (eager NOT taken: a copy of `eager.json` stood in as `eager_after.json`; the audit and the tokens
on this setup agent's own transcript, named for both sides in the trial's `agents.json`); step 1 (the programs
check on `tc_00` and `vm_00`, two minutes with three processes; 8 GPU jobs, ONE AT A TIME AND ALL UNTIMED, 602 s
of GPU time in all, the first waited 6.5 minutes in the queue); step 2 (no CPU test: no state changed the
compiler's source; `run_states.py` twice, status 1 as it must be with a WRONG program); step 3 (the verdicts; the
private directory at mode 000). A second and a third run of the same command made nothing again (4 s).

What the trial did NOT show: the TIMED measurement of eager in step 0; check 4 as a TIMED job (it ran untimed,
beside the machine's other work: `vm_00` passed it all the same, but a speed taken so proves nothing about a
state); check 5 (a side's tests) and the longer test files, which run only for a state that changes the compiler's
SOURCE; two GPU lanes side by side (the trial's wrappers let one job through at a time); the wait for the deadline
and for an empty queue (`--no-wait`); a program WRONG in one of two runs only. A second planted change (the clone
on the way out of torch.compile's callable taken away) was NOT struck, and rightly: that state serves a call whose
earlier output is still alive another way (`mk_after_trial.py` says where); it was my wrong guess of a defect.

To run it again (8 untimed jobs of the queue, one at a time; it ends by opening the private directory, which the
chain closes): `source work_setup/start10/env.sh; GUARD_S=10800 $G bash work_setup/start10/trial_after.sh NAME`.
The scratch roots `work_setup/start10/after_trial_1` and `after_trial_cpu` (144 MB each) can be deleted.

## 6. What does not work, and what a tool forced to differ from the ninth climb

What a tool forced to differ from the ninth climb (each is said in the text a side reads, where it touches one):

1. **torch.compile's profile is of another kind.** The tool that `TORCH_COMPILE_PROF` switched on was lost with
   the old machine and was not installed again. The side's `PROF.md` (written again by its restoration) is
   PyTorch's own logging (`TORCH_LOGS`) and two scripts to save and run; torch.vm's is its package's report, by
   `TORCH_VM_PROF=PATH`. RULES.md's paragraph on the profile and the tc brief's sentence say so. `measure` and
   `check` take `TORCH_*PROF*` out of what they start but NOT `TORCH_LOGS` (the side's page warns; nobody tried).
2. **The private probes are lost** (changes made to a warm callable that nobody was told of), with their runner.
   `tools/checkstart.sh llm SIDE --private none` records that; RULES.md says recorded states "may also be looked
   at in other ways after the deadline"; step 2 of `after.sh` runs the unannounced PROGRAMS on every recorded state
   (`run_states.py`, written again).
3. `tools/survey.py` reads the torch.vm function a configuration's wrapper carries as `.compiled` (the published
   final configuration of torch.vm returns such a wrapper; the survey refused it).
4. `tools/mkprompts.py` takes the task as an argument (`llm`) and `tools/putskill.sh` one side alone
   (`HILL_SKILL_ONLY`): the other tasks of `tasks.json` are not set up here, and the two texts come from
   different places at different times.
5. `tools/tokens.py`, `tools/audit.py`: the run's number comes from the directory's name (`(run 10)`), the
   transcripts' directory from `agents.json`; the audit has a kind "setup files" for the places RULES.md now names.
6. torch.vm's tree does not have the last change of its ninth climb (its last row's own code was lost): its start
   state is its published final configuration on the package's library. Its README says so.

What does not work, or is not as one would expect:

- `tools/account.py` ended with `KeyError: 'held_s'` on this harness (it is the sixth climb's tool and never read
  `agents.json`). It now accounts from the queue's log: `python3 -I tools/account.py` (the window is llm's climb;
  or `--start EPOCH --end EPOCH`). Tried on three hours of 5 December (`work_setup/start10/logs/account_try_2.out`).
- Step 0 of `after.sh` is a TIMED job that nobody has run here; `after.sh`'s own cores at the deadline are 8-19 by
  default, where the machine's other work was on 5 December: `HILL_AFTER_SPARE="CORES CORES" bash start.sh llm`
  (or the same variable on `after.sh` by hand) names others.
- The machine's lock: section 1, note 12. A climb beside test lanes that hold the lock shared for up to 40 minutes
  each makes every timed job of both sides wait for them.
- `tools/mktask.sh` would take the checks' scripts from `/home/dev/local/hill9`, which is not on this machine (not
  needed: llm is set up).
- torch.vm's `prior/published/run5/yolov3/journal.md`, line 40, quotes the first words of four notes of
  torch.compile's rows, as it was published. Left as published; the copies under `llm/tc/prior/published/` were
  not screened by me.
