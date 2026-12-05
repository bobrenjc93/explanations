"""tb_guard_copy.py: the two readings tools/guard.py asks for: resident(pid) and memory_in_use().
WRITTEN NEW for hill10 (the restore of 4 December): the ninth climb's guard loaded
/home/dev/local/cfgloop/guard/tb_guard_copy.py, a file of the machine's other work that was not published and that
the restore may not read. What is here follows guard.py's own words for what it stops on: a command that "holds
more than CAP_GB" (its whole session), and a container that "has more than half of its memory in use (page cache
not counted)".
  resident(pid)     bytes resident in the processes of PID's session (guard.py starts the command as the leader of
                    a session of its own) and in their descendants that left it. Shared pages are counted once per
                    process that maps them: an upper bound.
  memory_in_use()   the container's memory in use as a share of its limit, page cache not counted: cgroup v2's
                    memory.current less active_file and inactive_file of memory.stat, over memory.max (over the
                    machine's MemTotal where the cgroup has no limit)."""
import os

PAGE = os.sysconf("SC_PAGE_SIZE")
CGROUP = "/sys/fs/cgroup"


def _stat(pid):
    """(parent, session, resident pages) of a process, or None when it is gone."""
    try:
        fields = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(fields[1]), int(fields[3]), int(fields[21])
    except (OSError, IndexError, ValueError):
        return None


def resident(pid):
    table = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            one = _stat(name)
            if one:
                table[int(name)] = one
    mine = {p for p, (_, session, _) in table.items() if session == pid or p == pid}
    grew = True
    while grew:  # descendants that made a session of their own
        grew = False
        for p, (parent, _, _) in table.items():
            if p not in mine and parent in mine:
                mine.add(p)
                grew = True
    return sum(table[p][2] for p in mine) * PAGE


def memory_in_use():
    try:
        current = int(open(f"{CGROUP}/memory.current").read())
        limit = open(f"{CGROUP}/memory.max").read().strip()
        cache = 0
        for line in open(f"{CGROUP}/memory.stat"):
            name, _, value = line.partition(" ")
            if name in ("active_file", "inactive_file"):
                cache += int(value)
        if limit == "max":
            limit = next(int(line.split()[1]) * 1024 for line in open("/proc/meminfo") if line.startswith("MemTotal:"))
        return max(0, current - cache) / int(limit)
    except (OSError, ValueError, StopIteration):
        return 0.0
