# The profile of torch.vm on this side (task seq2seq): how it is switched on here

The profile is your package's own (`tree/torch/vm/_prof*.py`): nothing is installed beside it and nothing in your
boot directory turns it on. WHAT THE REPORT HOLDS and how to work from it is the package's text: section 10 of
`SKILL.md` (and its sections 1 and 2), and the page `reference/profile.md`
(`/home/dev/local/hill11/run seq2seq vm python -m torch.vm profile`). This page says only how it is reached HERE.

    /home/dev/local/hill11/run seq2seq vm --gpu --untimed --limit 300 env TORCH_VM_PROF=/home/dev/local/hill11/seq2seq/vm/work/prof.md python YOUR_PROGRAM.py

**The switch is the variable `TORCH_VM_PROF=PATH`, set on a command you start with `run`** (`env NAME=VALUE ...`
behind `run`'s own words, as above: `run` hands the environment on). `torch.vm` turns the profile on when it is
imported with the variable set; nothing in the program changes, and its shape follows no convention. When the
process ends (it returns, `sys.exit`, an exception) the report is at the PATH you gave (`prof.md` above) and its
data beside it (`prof.json`); line 2 of the report is `NEXT: the largest cost -> the move`. A process that is killed
or ends through `os._exit` writes none: A GPU JOB THAT IS STOPPED AT ITS LIMIT IS KILLED, so give it a limit it
fits, or `TORCH_VM_PROF_AFTER=N` (the report is written when call N of a compiled function has returned).
The other variables (`TORCH_VM_PROF_KERNELS=N`: each kernel's time inside the step; `TORCH_VM_PROF_CHECK=SHARE`:
a share of the calls run a second time as written and compared) are in the page's table and go on the same line.

- Give PATH as a whole path under your side's directory (`work/` is yours): the working directory of a command
  is wherever you started it. A report written to a path that holds one is compared with it (the report's part 6).
- With the GPU it is ONE UNTIMED JOB of the queue (`--gpu --untimed`, at most 300 s): the profile is not a timing,
  and its times in a job that shares the GPU are the profile's own (the page's "Method and cost"); a step's time
  comes from `measure`. On the CPU (no `--gpu`) the same line works for the operators, the regions and the cuts.
- `measure`, `check` and the checks after the deadline take every variable named `TORCH_*PROF*` out of the
  environment of what they start: a report is never part of a measurement or of a check, and a recorded state
  that needs the variable does not have it there.
- A program to start with: the survey, which builds your current `config.py` as the benchmark does and makes 100
  calls: `... env TORCH_VM_PROF=/home/dev/local/hill11/seq2seq/vm/work/prof.md python /home/dev/local/hill11/tools/survey.py seq2seq vm`
  (tried on your start state before the start, 6 December, as an untimed job: 119 s of GPU time for the survey's 100
  calls with a filled compile cache; the report was written (114 lines) and has every part; its line 2 began
  `NEXT: 7,948.7 of 16,112 operators per call run outside regions -> ...`. Its times are those of a GPU and of
  cores shared with other work and say nothing of a call, whose time comes from `measure`)
