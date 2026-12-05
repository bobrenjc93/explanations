"""stage_tc_prompt.py: what tools/mkprompts.py WOULD write as prompt_tc_llm.txt once llm/tc has its SKILL.md and
PROF.md (the coordinator's), written to work_setup/start10/staged/prompt_tc_llm.txt for reading. It runs
mkprompts.py's own text with the two files taken as present; the brief itself is made by
`python3 -I tools/mkprompts.py llm` when they are."""
import os, sys

H = "/home/dev/local/hill10"
src = open(f"{H}/tools/mkprompts.py").read().split("\ndiffer = []")[0]
sys.argv = ["mkprompts.py"]
g = {"__file__": f"{H}/tools/mkprompts.py", "__name__": "staged"}
exec(compile(src, "mkprompts.py", "exec"), g)
real = os.path.exists
assumed = {f"{H}/llm/tc/SKILL.md", f"{H}/llm/tc/PROF.md"}
os.path.exists = lambda p: p in assumed or real(p)
text = g["brief"]("tc", "llm")
os.path.exists = real
out = f"{H}/work_setup/start10/staged/prompt_tc_llm.txt"
open(out, "w").write(text)
print(f"{out}: {len(text)} characters (assumed present: {', '.join(sorted(a for a in assumed if not real(a))) or 'nothing: both files are there'})")
