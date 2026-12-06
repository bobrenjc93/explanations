"""cores.py: the cores of the experiment, from cores.json (or the file HILL_CORES_JSON names: a dry run on other
cores). timed(): the timing cores; lanes(n): them in n groups (the GPU lanes of the checks); cpu_lanes(task): the
two sides' own cores of a task in groups of three (the CPU lanes of the checks, free after the deadline).
`python3 -I cores.py timed` prints the timing cores (for shell scripts); `cores.py share I N` the I-th (from 0) of N
equal parts of them.
Unchanged from hill6 (hill11: cpu_lanes takes the size of a group; share() is new)."""
import json, os, sys

PATH = os.environ.get("HILL_CORES_JSON") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cores.json")


def _list(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def _spec(cores):
    return ",".join(str(c) for c in cores) if len(cores) < 2 or cores[-1] - cores[0] != len(cores) - 1 else f"{cores[0]}-{cores[-1]}"


def timed():
    return json.load(open(PATH))["timed"]


def lanes(n):
    cores = _list(timed())
    size, extra = divmod(len(cores), n)
    out, at = [], 0
    for i in range(n):
        take = size + (1 if i < extra else 0)
        out.append(_spec(cores[at:at + take]))
        at += take
    return out


def share(i, n):
    """The I-th (from 0) of N equal parts of the timing cores: the cores of one task's GPU workers where the checks
    of N tasks run at once (tools/after.sh; hill11)."""
    cores = _list(timed())
    size = len(cores) // n
    return _spec(cores[i * size:(i + 1) * size] if size else cores)


def cpu_lanes(task, size=3):
    """The two sides' own cores of a task in groups of SIZE (hill11: the checks' test jobs take groups of two)."""
    sides = json.load(open(PATH))[task]
    cores = _list(sides["tc"]) + _list(sides["vm"])
    return [_spec(cores[i:i + size]) for i in range(0, len(cores) - len(cores) % size or len(cores), size)]


if __name__ == "__main__":
    print(timed() if sys.argv[1:] == ["timed"] else share(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "share" else
          ",".join(lanes(int(sys.argv[2])) if sys.argv[1] == "lanes" else cpu_lanes(sys.argv[2])))
