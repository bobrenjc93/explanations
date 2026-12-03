"""hill_gate.py: how a process of bench.py stands still between the places of a measurement. Imported by every
TASK/bench.py (--gate DIR) and by tools/dry_bench.py; measure.py is the other end.
New in hill7 (hill6's bench.py ran from start to end under one lock): a timed process is prepared (start, model,
compile, warm-up) in an UNTIMED place, parks, and only settles and times in the TIMED place.

The directory DIR, one per process:
  pid            this process (a session leader: measure continues and kills its group)
  compiled.json  the first call is done (measure then starts the next process: it finds the compile cache)
  ready.json     prepared; the process then stops itself (SIGSTOP)
  go.json        measure: {"take": K, ...} or {"finish": true}; written before it continues the process (SIGCONT)
                 New in hill9 (9c): {"awake": K}: the process stays AWAKE and idle (it looks every 50 ms) until
                 the word for take K comes: measure creates and releases the idle CUDA context of
                 tools/idle_context.py meanwhile, which a process must be awake for.
  take_K.json    the K-th take's numbers; the process stops itself again
A process that is continued without its go.json stops again, and measure continues a process that stopped after
go.json was written: neither side can miss the other."""
import json, os, signal, time


class Gate:
    def __init__(self, d):
        self.d = d
        os.makedirs(d, exist_ok=True)
        self.say("pid", os.getpid(), plain=True)

    def say(self, name, value, plain=False):
        path = os.path.join(self.d, name if plain else name + ".json")
        with open(path + ".tmp", "w") as f:
            f.write(str(value) if plain else json.dumps(value))
        os.replace(path + ".tmp", path)

    def go(self):
        try:
            with open(os.path.join(self.d, "go.json")) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def park(self, take):
        """Stands still until measure names take TAKE (returns its go.json) or says finish (returns None)."""
        while True:
            go = self.go()
            if go.get("finish"):
                return None
            if go.get("take") == take:
                return go
            if go.get("awake") == take:  # awake and idle until the take's word comes (the idle context is made meanwhile)
                time.sleep(0.05)
                continue
            os.kill(os.getpid(), signal.SIGSTOP)
