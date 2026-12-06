"""compare_trees.py A B [--map FROM=TO] [--ignore NAME,...] [--follow SUBDIR]: two trees file for file: regular files by
content, links by target (with FROM replaced by TO in A's; under SUBDIR: by the content of what they lead to), what is only in one. Prints the differences (at most 60) and the counts.
Exit status 1 when anything differs. Reads only. __pycache__ and .git are never compared."""
import filecmp, os, sys

a, b = sys.argv[1:3]
maps = [x.split("=", 1) for i, x in enumerate(sys.argv) if sys.argv[i - 1] == "--map"]
follow = next((x for i, x in enumerate(sys.argv) if sys.argv[i - 1] == "--follow"), None)
ignore = set(next((x for i, x in enumerate(sys.argv) if sys.argv[i - 1] == "--ignore"), "").split(",")) | {"__pycache__", ".git"}


def walk(root):
    out = {}
    for d, subdirs, files in os.walk(root):
        subdirs[:] = [s for s in subdirs if s not in ignore]
        for name in list(subdirs):
            if os.path.islink(os.path.join(d, name)):
                out[os.path.relpath(os.path.join(d, name), root)] = "link"
                subdirs.remove(name)
        for name in files:
            if name in ignore or name.endswith(".pyc"):
                continue
            p = os.path.join(d, name)
            out[os.path.relpath(p, root)] = "link" if os.path.islink(p) else "file"
    return out


A, B = walk(a), walk(b)
diff = []
for rel in sorted(set(A) | set(B)):
    if rel not in B:
        diff.append(f"only in A: {rel}")
    elif rel not in A:
        diff.append(f"only in B: {rel}")
    elif A[rel] != B[rel]:
        diff.append(f"{A[rel]} in A, {B[rel]} in B: {rel}")
    elif A[rel] == "link" and follow and rel.startswith(follow + "/"):
        ra, rb = os.path.realpath(os.path.join(a, rel)), os.path.realpath(os.path.join(b, rel))
        if not (os.path.isfile(ra) and os.path.isfile(rb) and filecmp.cmp(ra, rb, shallow=False)):
            diff.append(f"what the links lead to differs: {rel}: {ra} | {rb}")
    elif A[rel] == "link":
        ta, tb = os.readlink(os.path.join(a, rel)), os.readlink(os.path.join(b, rel))
        for frm, to in maps:
            ta = ta.replace(frm, to)
        if ta != tb:
            diff.append(f"links differ: {rel}: {ta} | {tb}")
    elif not filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False):
        diff.append(f"differs: {rel}")
for line in diff[:60]:
    print(line)
print(f"A: {len(A)} entries ({sum(v == 'link' for v in A.values())} links); B: {len(B)} ({sum(v == 'link' for v in B.values())} links); {len(diff)} differences")
sys.exit(1 if diff else 0)
