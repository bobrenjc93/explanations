"""overlay.py DEST: a tree of the torch package of today's build that stands on its own: every Python file a copy
(so it can be changed without changing the build), the compiled libraries links to the copy of the build's
binaries kept in /home/dev/local/hill11/build (so the build may move on without changing what is measured), and
everything else a link to where the build has it.
Unchanged from hill6 but for the path."""
import os, shutil, sys

SRC = os.path.join(os.environ["HILL_BUILD_SRC"], "tree", "torch")  # today's build: set by setup.sh
BUILD = os.environ.get("HILL_BUILD_DIR") or "/home/dev/local/hill11/build"  # a task on another commit has a build directory of its own
DEST = os.path.join(sys.argv[1], "torch")
LINK_DIRS = {"lib", "include", "bin", "share", "csrc", "test"}
COPY = (".py", ".pyi", ".yaml", ".yml", ".json", ".txt", ".toml", ".typed", ".md", ".jinja", ".j2")
copied = linked = 0
for d, subdirs, files in os.walk(SRC):
    rel = os.path.relpath(d, SRC)
    if rel == ".":
        for name in sorted(os.listdir(d)):
            if name in LINK_DIRS and os.path.isdir(os.path.join(d, name)):
                if name in subdirs:
                    subdirs.remove(name)
                link = os.path.join(DEST, name)
                if os.path.lexists(link):
                    os.unlink(link)
                os.makedirs(DEST, exist_ok=True)
                own = os.path.join(BUILD, name)
                os.symlink(own if os.path.isdir(own) else os.path.realpath(os.path.join(d, name)), link)
                linked += 1
    subdirs[:] = [s for s in subdirs if s != "__pycache__" and not (rel == "." and s in LINK_DIRS)]
    out = os.path.normpath(os.path.join(DEST, rel))
    os.makedirs(out, exist_ok=True)
    for name in files:
        a, b = os.path.join(d, name), os.path.join(out, name)
        if rel == "." and name in LINK_DIRS:
            continue
        if os.path.lexists(b):
            os.unlink(b)
        if name.endswith(COPY) and os.path.getsize(a) < 4 << 20:
            shutil.copy2(a, b); copied += 1
        elif rel == "." and os.path.exists(os.path.join(BUILD, name)):
            os.symlink(os.path.join(BUILD, name), b); linked += 1
        else:
            os.symlink(os.path.realpath(a), b); linked += 1
print(f"{DEST}: {copied} files copied, {linked} linked")
