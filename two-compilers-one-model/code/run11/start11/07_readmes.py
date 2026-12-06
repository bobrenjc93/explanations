#!/usr/bin/env python3
"""07_readmes.py [--check]: README.md of the four sides of the eleventh climb, made from the tenth's four READMEs
(/home/dev/local/hill10/{llm,generate}/{tc,vm}/README.md, read only) by NAMED REPLACEMENTS: every paragraph that is
not replaced here is the tenth's, with the experiment's path rewritten. A replacement whose old text is not found
stops the script: nothing is written by halves. A task that has started is not touched; --check writes nothing and
says which README differs from what this would write.

What is new, by side (the brief of the eleventh climb, /home/dev/local/cfgloop/r31/BRIEF_hill11.md):
  llm/tc, llm/vm     at the top of WHERE YOU START: what the reading of the side's best state of the tenth climb
                     refused and why, in the reading's words (quoted from prior/tenth/reading.txt, which is the
                     published reading), the rule on refused changes, and THE FIRST THING TO LOOK AT IS THE STEP'S
                     TIME BY KERNEL with A MARKED PLACE for the coordinator's table ([C], docs/START11.md):
                         <!-- KERNEL TIME TABLE: ... -->  (NOT WRITTEN YET: ...)  <!-- END OF KERNEL TIME TABLE -->
                     llm/vm also: the weakness the reading names that stays in (_ROWS_CHUNK), the engine's text of
                     the run ahead under a new heading (it is ON in the start state now), and a second marked
                     place, empty, for a kernel pass installed before the start (work_setup/start11/install_pair.sh).
  seq2seq/tc, /vm    from generate's READMEs (a stock start): WHERE YOU START (stock, EMPTY reusable/), and EXACTLY
                     what the side may read of its own earlier published work (prior/, text only). seq2seq/vm: the
                     tree is the engine and package of the pull request's head (commit 05f24e59a11), with a marked
                     place for the engine's own words ([C], as START10 step 3).
The quotations are checked against the reading's file: a quoted line that is not in it stops the script."""
import os, re, sys

H10, H = "/home/dev/local/hill10", "/home/dev/local/hill11"
CHECK = "--check" in sys.argv
RULE = "A CHANGE THAT A READING REFUSED IS NOT HANDED IN AGAIN IN THE SAME FORM; A STATE THAT HAS IT IS STRUCK AFTER THE DEADLINE, WHATEVER ITS CHECKS SAY."


def between(text, start, end):
    """(before, the part from START up to END, after): START and END once each, END behind START."""
    assert text.count(start) == 1, (text.count(start), start[:60])
    i = text.index(start)
    j = text.index(end, i)
    return text[:i], text[i:j], text[j:]


def quoted(reading, block):
    """BLOCK (lines of the reading, each indented by six spaces here) must be the reading's own lines."""
    for line in block.splitlines():
        line = line.strip()
        if line and line != "[...]" and line not in reading:
            sys.exit(f"07_readmes: a quoted line is not in the reading: {line[:100]}")
    return block


TABLE = """<!-- KERNEL TIME TABLE: the coordinator puts the step's time by kernel on this side's start state between this line and the next marker, before the start -->
  (NOT WRITTEN YET: the table of the step's time by kernel goes here before the start)
<!-- END OF KERNEL TIME TABLE -->
"""

# ---------------------------------------------------------------------------------------------------------- llm tc
tc_reading = open(f"{H}/llm/tc/prior/tenth/reading.txt").read()
TC_QUOTE = quoted(tc_reading, """      The best state has one serious defect, new in this climb: the pair kernel's count words are used after their
      memory is freed. After 56 recordings in one process, the call hangs for good on the task's own model, and a
      replay can write into a tensor of the caller's. It is in rows 2 to 6 (448079ef3b ... b332804390); row 1
      (1e6dcf9da9, 9,171) and the start state do not have it. Everything else of this climb held up: torch/ is
      untouched, the pair kernel and the new attention kernel are bit for bit the kernels they replace, start and best
      give the same bits on the task's model, the fetch-ahead stays inside live tensors, and a take-back is exact.
      [...]
      Code path (best/reusable/small_batch.py, _sync_words, lines 726-743):
      - A recorded pair launch gets its two count words as a row of a pool tensor, `pool[0][pool[1] - 1]`. Only the
        module's dict holds that tensor: the row is a local of `_pair`, and the kernel wrapper keeps no reference.
      - Any call outside a capture replaces the pool when fewer than 1024 of its 4096 rows are left:
        `_sync_pools[device.index] = [torch.zeros(4096, 2, ...), 0]`. The old tensor's memory goes back to the
        allocator, while every earlier recording still has its address baked in.
      - The recordings' anchors (lean_cudagraph) hold the static inputs only, so nothing protects the words.
      - A replay then counts in memory that belongs to something else. Its second product's 64 blocks spin in
        `while (atomicAdd(sync, 0) != n1) { }`. A first word that starts at c != 0 ends at 64 + c and never equals 64.
      [...]
      - Row 1's _sync_words has no restock (it returns None when the pool is used up, and the two launches are
        recorded instead). The journal's "the pool of count words restocks itself outside captures (done)", written
        behind official #1, is the change that brought the defect in.
      [...]
      What it means: a process that makes 56 recordings (new weight addresses, recompiles, more callables; the checks
      make far fewer, which is why they pass) and then compiles anything again loses every earlier recording. The next
      replay never ends, torch.cuda.synchronize() never returns, and the process has to be killed. Until then a
      replay may add 64 and n2 into two int32 words of whatever tensor now lives there.
      [...]
      The one thing in this climb that is wrong for programs in general is in rows 2 to 6, beside the
      gains and not what they rest on: the restocked pool of count words (finding 1). Row 1 at 9,171 has every part
      of the pair kernel's gain without it.
""")
TC_START = f"""- WHERE YOU START (RULES.md; `start_state.txt` beside this file is the record).
  **WHAT THE READING OF YOUR BEST STATE REFUSED, AND WHY.** After the tenth climb's deadline an independent reader
  read what your best state (your row 6 there, 9,754 tokens/s) had changed against your start. It refused ONE
  change: the pool of the pair kernel's count words that RESTOCKS ITSELF (`_sync_words` in
  `reusable/small_batch.py`), which came in behind your row 1 and is in the states of your rows 2 to 6. In the
  reading's words (the whole reading: `prior/tenth/reading.txt`):

{TC_QUOTE}
  **THE RULE (RULES.md):
  {RULE}**
  What the same form is here: count words whose memory can be freed, handed out again or replaced while a recording
  still has their address. A pool that every recording which uses a row of it
  keeps alive, or that is never replaced, is another form; the note of the row that brings it says how the words
  are kept. The checks passed your rows 2 to 6: they make far fewer recordings than the 56 that arm the defect.
  **So you start from your state of the tenth climb's first row** (9,171 / 9,555 tokens/s there): `config.py`
  (`start_config.py` is the same file) and the modules of `tree/reusable/` are that state's, which has the pair
  kernel and no restock (when its 4096 rows are used up, after 74 recordings of the step, later recordings record
  the two launches and run at the earlier speed: the reading's finding 3b). The compiler's source in `tree/torch`
  is the build's, unchanged. The model is the task's source as it is written.
  NOT REFUSED, and not in your start state: what your rows 2 to 6 gained beside the restock (the fetch-ahead of the
  next weights by the idle blocks, rows 2, 3, 5 and 6: 569 tokens/s together; the attention kernel's softmax once a
  block, row 4). The reading refused none of them ("Everything else of this climb held up"; of the fetch-ahead: "it
  is safe anywhere (reads inside live tensors) but tuned nowhere else"); they are yours to put back, as steps,
  measured and recorded. Your final state's modules are in `prior/published/run10/llm/reusable/`, the restock among
  them.
  **THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL.** What the tenth climb showed: the gap between the two
  sides is kernel time on the device (a step back to back: 783 us in your best state, 901 us in the other side's),
  and your gains of that climb were all on the device. The table of your start state's step:
{TABLE}- Your side's earlier work, to READ AND REUSE: `/home/dev/local/hill11/llm/tc/prior/` (start with its `README.md`):
  the reading of your best state (`tenth/reading.txt`) and what the checks said of your states (`tenth/checks.txt`);
  what you published of the tenth climb (`published/run10/llm/`: configuration, journal, rows, and the modules of
  your final state's `reusable/`); and your `prior/` of the tenth climb as it was (what was published of the climbs
  four to nine; `restoration/`, whose `SUMMARY.txt` is the map of the modules the tenth climb started from). Your
  `journal.md` and `log.jsonl` of this climb start empty. What you take from `prior/` you put in yourself.
"""

# ---------------------------------------------------------------------------------------------------------- llm vm
vm_reading = open(f"{H}/llm/vm/prior/tenth/reading.txt").read()
VM_QUOTE_1 = quoted(vm_reading, """      1. host.huge_code() acts on addresses it read earlier, with nothing checking they are still the same mapping.
         Kind: crash; memory of another owner replaced. Row 3. Start tree: the function does not exist.
         The places are read once from /proc/self/maps; then, place by place, 2 MB are copied from the address
         (ctypes.memmove, host.py line 316) and the copy is moved over it with mremap(MREMAP_FIXED). Every ctypes call
         gives up the interpreter. The docstring states the assumption ("no other thread unloads a library
         meanwhile"); nothing enforces it.
      [...]
         The task's process does not unload anything at that moment, so the task is not affected.
      [...]
      Row 3 (host.huge_code): not as it is. With fixes: look at each place again right before moving it and say in
             the docstring that no thread may map or unmap meanwhile; skip the move when the copy is not a huge page;
             state the time of the call and the kind of memory; add tests.
""")
VM_QUOTE_2 = quoted(vm_reading, """      2. _ROWS_CHUNK 4096 -> 256 is tuned to the task's table (56 rows of 16 KB) and slows other regions.
         Kind: holds only for the task; unstated cost. Row 2.
         The launch that saves what a run ahead writes has a grid of (entries) x (blocks of the LARGEST entry); with 256
         units a block the second number is 16 times larger for every entry, and the blocks of the small entries start
         and end with nothing to do.
      [...]
             The task's shape gains 1 to 2 us a call (the author's own number: 912.9 -> 910.2 us); a region with one
             larger written buffer loses 14 us (13%) to 133 us (2.1 times). Start against best as shipped: 121.7 us
             (start, 4096) against 248.9 us (best, 256) for the second shape.
      [...]
      Row 2 (all-rows kernels; _ROWS_CHUNK): the kernels as they are; _ROWS_CHUNK with a fix (choose the units a block
             from the table, or keep 4096 unless every entry is small), not as it is.
""")
VM_START_HEAD = f"""- WHERE YOU START (RULES.md; `start_state.txt` beside this file is the record).
  **WHAT THE READING OF YOUR BEST STATE REFUSED, AND WHY.** After the tenth climb's deadline an independent reader
  read what your best state (your row 8 there, 8,452 tokens/s) had changed in your compiler against your start. It
  refused ONE change: `host.huge_code()` (your row 3: the process's code moved into huge pages), as your
  configuration called it. In the reading's words (the whole reading: `prior/tenth/reading.txt`):

{VM_QUOTE_1}
  **THE RULE (RULES.md):
  {RULE}**
  What the same form is here: a call of `host.huge_code()` as it is in your tree's
  library (the function is still there: `tree/torch/vm/library/host.py`; your configuration does not call it), or
  any move of the process's code that acts on addresses read earlier without looking at each place again. The
  function with the reading's fixes is another form; the note of the row that calls it says what was fixed. The
  checks passed your rows 3 to 8: the task's process unloads nothing at that moment.
  **So you start from your last state of the tenth climb without that call.** Your TREE is that state's (row 8,
  8,452 / 8,869 tokens/s there): the compiler's source with everything your eight rows changed, and the engine
  library built on this machine from that source (the same symbols and sizes as the state's own; it is not the same
  bytes, because a build's path is in Rust's symbol hashes). Your `config.py` (`start_config.py` is the same file)
  is that state's configuration without the call of `host.huge_code()`: the library's decode-step recipe with the
  run ahead on (`decode_step.passes(model, ahead=True)`) and the heap in transparent huge pages; it is the
  configuration of your rows 1 and 2. `tree/reusable/` is empty.
  **A WEAKNESS THE READING NAMES THAT IS STILL IN YOUR TREE** (told to you; it is not the refused change, and a
  state is not struck for having it as it is): `_ROWS_CHUNK = 256`, the block size of the launch that saves what a
  run ahead writes (your row 2), set for this task's table. In the reading's words:

{VM_QUOTE_2}
  **THE FIRST THING TO LOOK AT IS THE STEP'S TIME BY KERNEL.** What the tenth climb showed: the gap between the two
  sides is kernel time on the device (a step back to back: 901 us in your best state, 783 us in the other side's).
  Your side spent 173 of its 180 minutes of that climb on host work that was 5% of a call. The table of your start
  state's step:
{TABLE}<!-- KERNEL PASS TEXT: work_setup/start11/install_pair.sh puts what a kernel pass installed in this tree before the start is, in its author's words, between this line and the next marker; nothing stands here when none was installed -->
<!-- END OF KERNEL PASS TEXT -->
- THE RUN AHEAD (added to the engine before the tenth climb; your start state USES it: `ahead=True` in your
  `config.py`). In the engine's own words:
"""
VM_PRIOR = """- Your side's earlier work, to READ AND REUSE: `/home/dev/local/hill11/llm/vm/prior/` (start with its `README.md`):
  the reading of your best state (`tenth/reading.txt`) and what the checks said of your states (`tenth/checks.txt`);
  what you published of the tenth climb (`published/run10/llm/`: configuration, journal, rows, and your changes to
  the compiler as a patch: all of them are in your tree); and your `prior/` of the tenth climb as it was (what was
  published of the climbs four to nine). The modules of `reusable/` that the configurations of the climbs four to
  seven import are lost; what became of them is in the library below. Your `journal.md` and `log.jsonl` of this
  climb start empty. What you take from `prior/` you put in yourself.
"""

# ---------------------------------------------------------------------------------------------------------- seq2seq
S2S_TC = """- WHERE YOU START (RULES.md): `config.py` is the STOCK configuration (`start_config.py` is the same file): the model
  as it is written under `torch.compile` at its defaults. `tree/torch` is the build's, unchanged; `tree/reusable/`
  is EMPTY; the model is the task's source as it is written. Neither side has worked on this task in any climb.
- WHAT YOU MAY READ OF YOUR SIDE'S EARLIER PUBLISHED WORK, EXACTLY: `/home/dev/local/hill11/seq2seq/tc/prior/` (start
  with its `README.md`), and nothing else. It holds, AS TEXT, what was published of side tc's work on the OTHER
  tasks in the climbs four to ten: per climb and task the final configuration, the start configuration, the journal
  and the official rows with their notes. It holds no module of code (the `reusable/` packages those configurations
  import), and you fetch none from anywhere: not from `/home/dev/local/hill11/llm/` (the other task of this
  experiment; your own side's directory there too), not from `/home/dev/local/hill10` or an earlier experiment's
  directories, not from a published copy on this machine. `SKILL.md` and `PROF.md` were written from that work and
  are yours as they are. What you write for this task after reading is your own step: in `config.py` or in your
  tree, measured and recorded like any other.
"""
S2S_VM = """- WHERE YOU START (RULES.md): `config.py` is the STOCK configuration (`start_config.py` is the same file): the model
  as it is written under `torch.vm` at its defaults. `tree/reusable/` is EMPTY; the model is the task's source as
  it is written. Neither side has worked on this task in any climb.
- YOUR TREE'S ENGINE AND PACKAGE are those of the pull request's head (commit 05f24e59a11 of the checkout): its
  default passes, its library, its skill text (`SKILL.md` beside this file is the package's own, copied from your
  tree). It is a later engine than the one the other task's `torch.vm` side works on. In the engine's own words:
<!-- ENGINE TEXT: the coordinator puts the engine's own description of what this commit's engine and library have between this line and the next marker, before the start -->
  (NOT WRITTEN YET: the engine's text goes here before the start)
<!-- END OF ENGINE TEXT -->
- WHAT YOU MAY READ OF YOUR SIDE'S EARLIER PUBLISHED WORK, EXACTLY: `/home/dev/local/hill11/seq2seq/vm/prior/` (start
  with its `README.md`), and nothing else. It holds, AS TEXT, what was published of side vm's work on the OTHER
  tasks in the climbs four to ten: per climb and task the final configuration, the start configuration, the journal
  and the official rows with their notes. It holds no module of code, no patch and no recorded state, and you fetch
  none from anywhere: not from `/home/dev/local/hill11/llm/` (the other task of this experiment; your own side's
  directory there too), not from `/home/dev/local/hill10` or an earlier experiment's directories, not from a
  published copy on this machine. What your compiler's package ships (the library below) is your compiler, and
  yours to use. What you write for this task after reading is your own step: in `config.py` or in your tree,
  measured and recorded like any other.
- THE LIBRARY of your tree. It ships in the package and holds what your side built in the earlier runs. Your stock
  `config.py` uses none of it: taking a recipe or a piece of it is a step of yours:
"""


def make():
    out = {}
    # ---- llm tc
    s = open(f"{H10}/llm/tc/README.md").read().replace(H10, H)
    head, old, tail = between(s, "- WHERE YOU START (RULES.md;", "- Useful: `TORCH_LOGS`")
    assert old.count("\n- ") == 1 and "Your side's earlier work, to READ" in old
    out["llm/tc"] = head + TC_START + tail
    # ---- llm vm
    s = open(f"{H10}/llm/vm/README.md").read().replace(H10, H)
    head, old, tail = between(s, "- WHERE YOU START (RULES.md;", "<!-- ENGINE TEXT:")
    assert "WHAT WAS ADDED TO THE ENGINE SINCE THE NINTH CLIMB" in old
    marker, engine, rest = between(tail, "<!-- ENGINE TEXT:", "<!-- END OF ENGINE TEXT -->")
    # The engine's text of the tenth: its first paragraph says OFF BY DEFAULT and gives the tenth's numbers before the
    # start; what follows ("THE RUN AHEAD: ...", the module's docstring) is the engine's own and stays word for word.
    i = engine.index("      THE RUN AHEAD: ``one_cuda_graph(ahead=True)``.")
    intro = ("<!-- ENGINE TEXT: the engine's own description of the keyword (the tenth climb's README had it; a change of the engine before the start brings its own words here) -->\n"
             "  `one_cuda_graph(ahead=True)` (`torch/vm/library/one_cuda_graph.py`) is a keyword of the lowering; the\n"
             "  decode-step recipe hands it through (`decode_step.passes(model, ahead=True)`, its catalog entry says so), and\n"
             "  `vm.lower_to(gm, bind=)` documents the protocol a lowering of your own would follow (`ahead(*inputs)`,\n"
             "  `kept(handed)`; its docstring in `torch/vm/_graph.py`, \"A run ahead\"). What the engine did with each call is\n"
             "  counted in `torch.vm.regions(fn)[i][\"ahead\"]` and printed by `torch.vm.explain` (launches kept, launches\n"
             "  taken back, and each reason \"no launch ahead: ...\"). Your tenth climb's first row\n"
             "  turned it on (8,218 -> 8,338 tokens/s with a synchronization after every call; 8,928 -> 8,759 without: the\n"
             "  launch that saves, the copy of the index and the launch that checks it cost device time), and your later rows\n"
             "  changed its module in your tree (`prior/published/run10/llm/changes_to_the_compiler.patch` has every line).\n"
             "  The engine's own words (the module's docstring as the tenth climb began; `ROWS`, `_SAVED`, `_INDEXED`,\n"
             "  `_CHECKED` are names of that module; your tree's file is what holds now):\n\n")
    rest_head, old2, rest_tail = between(rest, "- Your side's earlier work, to READ:", "- THE LIBRARY of your tree.")
    assert rest_head == "<!-- END OF ENGINE TEXT -->\n", rest_head[:80]
    lib_old = ("Your\n  `config.py` is one of its recipes at its defaults: every knob of the recipe is a keyword you can set there, and\n"
               "  taking another piece of the library is a step of yours (`prior/README.md` has the notes):")
    assert rest_tail.count(lib_old) == 1
    rest_tail = rest_tail.replace(lib_old, "Your\n  `config.py` is one of its recipes with one keyword set (`ahead=True`): every knob of the recipe is a keyword you can set\n"
                                           "  there, and taking another piece of the library is a step of yours (`prior/README_climbs_4_to_9.md` has the notes):")
    out["llm/vm"] = head + VM_START_HEAD + intro + engine[i:] + rest_head + VM_PRIOR + rest_tail
    # ---- seq2seq tc
    s = open(f"{H10}/generate/tc/README.md").read().replace(H10, H).replace("generate", "seq2seq")
    head, old, tail = between(s, "- Your side's earlier work, to READ:", "- Useful: `TORCH_LOGS`")
    assert "None of it is in your tree" in old
    s = head + S2S_TC + tail
    a = "(the stock program `/home/dev/local/hill11/seq2seq/stock.py`, the model's code and its cache in the transformers checkout, the checkpoint; read only)"
    assert s.count(a) == 1
    out["seq2seq/tc"] = s
    # ---- seq2seq vm
    s = open(f"{H10}/generate/vm/README.md").read().replace(H10, H).replace("generate", "seq2seq")
    head, old, tail = between(s, "- Your side's earlier work, to READ:", "  - `/home/dev/local/hill11/run seq2seq vm python -m torch.vm library` prints ONE SCREEN")
    assert "THE LIBRARY of your tree" in old and "Your stock\n  `config.py` uses none of it" in old
    s = head + S2S_VM + tail
    a = "  - To know where the time is: `TORCH_VM_PROF=1` (the report's `NEXT:` line names the largest part of a step;"
    assert s.count(a) == 1
    s = s.replace(a, "  - To know where the time is: `TORCH_VM_PROF=PATH` (`PROF.md` beside this file says how it is switched on here; the report's `NEXT:` line names the largest part of a step;")
    assert s.count("the commit both sides start from") == 1
    a = "Measured on\n  this build, yolov3 as it is written:"
    assert s.count(a) == 1
    s = s.replace(a, "Measured on\n  an earlier build of this engine (not again on this tree's), yolov3 as it is written:")
    s = s.replace("`tree/torch` is a complete copy of the Python of `torch` at\n  the commit both sides start from;",
                  "`tree/torch` is a complete copy of the Python of `torch` at\n  the commit the build was made from, with the engine and the package `torch.vm` of the pull request's head;")
    assert "pull request's head;" in s
    out["seq2seq/vm"] = s
    return out


texts = make()
for name, text in texts.items():
    task = name.split("/")[0]
    path = f"{H}/{name}/README.md"
    assert "hill10/" not in text.replace("/home/dev/local/hill10`", "").replace("`/home/dev/local/hill10` or an", "") or name.startswith("seq2seq"), name
    if CHECK:
        same = os.path.exists(path) and open(path).read() == text
        print(f"{name}/README.md: {'as this script writes it' if same else 'DIFFERS from what this script writes (or is not there)'}")
        continue
    if os.path.exists(f"{H}/{task}/start_time"):
        sys.exit(f"07_readmes: {task} has started: nothing touched")
    with open(path + ".new", "w") as f:
        f.write(text)
    os.replace(path + ".new", path)
    print(f"{name}/README.md: {len(text.splitlines())} lines; still to be written before the start: " + (", ".join(re.findall(r"NOT WRITTEN YET: ([^)]*)", text)) or "nothing"))
