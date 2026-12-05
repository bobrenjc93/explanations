"""mk_texts_diff.py: writes work_setup/start10/TEXTS.diff: every paragraph of the tenth climb's texts that differs
from the ninth climb's published text (work_setup/start10/before/), old against new; then the tools changed, as
unified diffs. Run again after any edit of a text: python3 -I work_setup/start10/mk_texts_diff.py"""
import difflib, os, re, subprocess, textwrap

H = "/home/dev/local/hill10"
S = f"{H}/work_setup/start10"
TEXTS = [  # (what, the ninth climb's text, the tenth climb's)
    ("RULES.md", f"{S}/before/RULES.md", f"{H}/RULES.md"),
    ("llm/TASK.md (tasksrc/llm/TASK.md is the same file)", f"{S}/before/llm_TASK.md", f"{H}/llm/TASK.md"),
    ("prompt_vm_llm.txt (written by tools/mkprompts.py)", f"{S}/before/prompt_vm_llm.txt", f"{H}/prompt_vm_llm.txt"),
    ("prompt_tc_llm.txt", f"{S}/before/prompt_tc_llm.txt", None),
    ("llm/vm/README.md", f"{S}/before/llm_vm/README.md", f"{H}/llm/vm/README.md"),
    ("llm/tc/README.md", f"{S}/before/llm_tc/README.md", None),
]
NEW = [("llm/vm/PROF.md", f"{H}/llm/vm/PROF.md"), ("llm/vm/prior/README.md", f"{H}/llm/vm/prior/README.md"),
       ("llm/tc/SKILL.md (from work_setup/skill_tc/SKILL.md by tools/putskill.sh)", f"{H}/llm/tc/SKILL.md"), ("llm/tc/PROF.md (a copy of work_setup/skill_tc/PROF.md)", f"{H}/llm/tc/PROF.md"),
       ("llm/tc/prior/README.md (the coordinator's; the section on restoration/ was APPENDED by work_setup/start10/tc_side.sh)", f"{H}/llm/tc/prior/README.md")]
TOOLS = ["mkprompts.py", "putskill.sh", "survey.py", "checkstart.sh", "fill_start.py", "startrows.sh", "audit.py", "tokens.py", "account.py", "after.sh", "putstart.sh", "mktask.sh", "watch_pair.py", "watch_loop.sh", "putprof.sh", "programs/states.py"]


def paragraphs(text):
    out, cur = [], []
    for line in text.split("\n"):
        if not line.strip() or (line.startswith("- ") and cur) or line.startswith("#") or line.startswith("<!--"):
            if cur:
                out.append("\n".join(cur))
            cur = [line] if line.strip() else []
        else:
            cur.append(line)
    if cur:
        out.append("\n".join(cur))
    return out


def shown(p):
    return "\n".join(textwrap.fill(line, 150, subsequent_indent="      ", break_long_words=False, break_on_hyphens=False) if len(line) > 150 else line for line in p.split("\n"))


def norm(p):
    return re.sub(r"\s+", " ", p).strip()


out = ["TEXTS.diff: the tenth climb's texts against the ninth climb's as they were published and restored in this workspace",
       "(copies of the ninth's: work_setup/start10/before/). Per file: every paragraph that changed, OLD against NEW; a paragraph",
       "is a block between blank lines, and a list's item is one. Paragraphs that only moved line breaks are not listed.",
       "Then: the new files, by name; then the tools that changed, as unified diffs. Made by work_setup/start10/mk_texts_diff.py.", ""]
for what, old, new in TEXTS:
    staged = None
    if new is None:  # side tc: the live file if it is already the tenth's, else the staged one
        live = f"{H}/{what.split(' ')[0]}"
        staged = f"{S}/staged/{what.split(' ')[0].replace('/', '_')}"
        new = live if os.path.exists(live) and open(live).read() != open(old).read() else staged
    a, b = paragraphs(open(old).read()), paragraphs(open(new).read())
    na, nb = [norm(p) for p in a], [norm(p) for p in b]
    changes = [op for op in difflib.SequenceMatcher(None, na, nb, autojunk=False).get_opcodes() if op[0] != "equal"]
    out.append("=" * 118)
    out.append(f"{what}: {len(changes)} place(s) changed" + (f"   [NOT INSTALLED YET: the new text is {os.path.relpath(new, H)}]" if new == staged else ""))
    out.append("=" * 118)
    for n, (tag, i1, i2, j1, j2) in enumerate(changes, 1):
        out.append(f"--- {n}. OLD" + (" (nothing: an addition)" if i1 == i2 else ""))
        out += [shown(p) for p in a[i1:i2]]
        out.append(f"+++ {n}. NEW" + (" (nothing: taken out)" if j1 == j2 else ""))
        out += [shown(p) for p in b[j1:j2]]
        out.append("")
out.append("=" * 118)
out.append("NEW FILES (no text of the ninth climb to hold them against)")
out.append("=" * 118)
for what, path in NEW:
    out.append(f"{what}: {len(open(path).read().splitlines())} lines" if os.path.exists(path) else f"{what}: NOT THERE")
for extra in ("staged/llm_tc_README.md", "staged/prompt_tc_llm.txt"):
    out.append(f"work_setup/start10/{extra}: {'staged for side tc' if os.path.exists(f'{S}/{extra}') else 'NOT THERE'}")
out.append("")
out.append("=" * 118)
out.append("TOOLS CHANGED (unified diffs against the restored ninth-climb files). NEW tools, not listed as diffs: start.sh, tools/preflight10.sh,")
out.append("machine/holders.sh, /home/dev/local/hill10_private/run_states.py (the lost file, written again), and the setup's own scripts under")
out.append("work_setup/start10/ (survey.sh, tc_side.sh, put_tc_texts.sh, stage_tc_prompt.py, mk_texts_diff.py, trial_start.sh, mk_after_trial.py, trial_after.sh).")
out.append("=" * 118)
for name in TOOLS:
    old, new = f"{S}/before/tools/{name.replace('/', '_')}", f"{H}/tools/{name}"
    if not os.path.exists(old) or open(old).read() == open(new).read():
        continue
    d = subprocess.run(["diff", "-u", "--label", f"ninth/tools/{name}", "--label", f"tenth/tools/{name}", old, new], capture_output=True, text=True).stdout
    out.append(d)
open(f"{S}/TEXTS.diff", "w").write("\n".join(out) + "\n")
print(f"{S}/TEXTS.diff: {len(out)} blocks, {sum(len(o.splitlines()) for o in out)} lines")
