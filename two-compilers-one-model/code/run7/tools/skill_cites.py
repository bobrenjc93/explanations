"""skill_cites.py FILE.md...: the example names a skill text cites, one per line: `NAME<TAB>MODES<TAB>FILES` (MODES `-` when none is named; FILES joined by commas).
Used by tools/putskill.sh, which refuses when a cited example has no file.

The text's own convention (the head of SKILL.md): "(`NAME MODE`)" is an example, run as
`python -m torch.vm.examples.NAME MODE`. Read here as: a parenthesis all of whose parts (split at `,` and `;`) are
either a backticked `NAME` / `NAME MODE...` (lower-case words; a mode may be several, also `a | b | c`), or a
reference of the text to itself ("section 6", "case B", "rule 5", "shows how", "prints the first two", ...: words
without a backtick around an item); and every `torch.vm.examples.NAME` written out. A parenthesis that mixes
backticked words with prose about them (`runs` 0; a `with`; `fn`: a partitioner; a list of states with "for a
call" in it) is not a citation. A bare `WORD` behind a `NAME MODE` of the same parenthesis is also a mode of NAME
(putskill.sh does not ask a file of a name that is a cited example's mode). The rule is syntactic and can be wrong both ways: putskill.sh prints what it
found, and `--allow NAME,NAME` passes names that are not examples."""
import re, sys

ITEM = re.compile(r"^`([a-z_][a-z0-9_]*)((?: [a-z0-9_|]+)*)`(?: [a-z ]+)?$")   # `name mode` and at most a few plain words behind it
SELF = re.compile(r"^(?:(?:the skill's )?section \d+(?:, (?:case [A-Z]|rule \d+))?|case [A-Z]|rule \d+|sections? \d+ and \d+)$")
cited = {}
for path in sys.argv[1:]:
    text = open(path).read()
    name = path.rsplit("/", 1)[-1]
    for m in re.finditer(r"\(([^()]*`[^()]*)\)", text):
        parts = [p.strip() for p in re.split(r"[,;]", m.group(1).replace("\n", " "))]
        parts = [re.sub(r"\s+", " ", p) for p in parts if p.strip()]
        items = [ITEM.match(p) for p in parts]
        if not all(i or SELF.match(p) for i, p in zip(items, parts)) or not any(items):
            continue
        named = None  # the last item of this parenthesis that named a mode: (`constructs a`, `b`, `c`) cites three modes
        for i in filter(None, items):
            cited.setdefault(i.group(1), [set(), set()])
            cited[i.group(1)][0].update(w for w in i.group(2).split() if w != "|")
            cited[i.group(1)][1].add(name)
            if i.group(2).strip():
                named = i.group(1)
            elif named:
                cited[named][0].add(i.group(1))
    for n in re.findall(r"torch\.vm\.examples\.([a-z_][a-z0-9_]*)", text):
        cited.setdefault(n, [set(), set()])[1].add(name)
for n in sorted(cited):
    print(f"{n}\t{' '.join(sorted(cited[n][0])) or '-'}\t{','.join(sorted(cited[n][1]))}")
