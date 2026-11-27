"""earlier.py: the two earlier climbs as the living page charts and tabulates them, written once to
report/earlier/ (the files the page's numbers for those climbs come from; make.py copies them to results/earlier).

- run1_tokens.json, run2_tokens.json: what each agent had spent (minutes, tokens) at each official measurement, as
  the earlier pages published it (their results/tokens.json).
- run2_states.json: for each official measurement of the second climb, whether its state passed every check, as
  the second climb's page tabulated it.
- summary.json: start, best recorded and best passing every check for each climb, each with where it is stated."""
import html, json, os, re, shutil, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "earlier")
os.makedirs(OUT, exist_ok=True)
PAGES = "/home/dev/local/explanations"
shutil.copy(f"{PAGES}/two-compilers-six-hours/results/tokens.json", f"{OUT}/run1_tokens.json")
shutil.copy(f"{PAGES}/two-compilers-rust-engine/results/tokens.json", f"{OUT}/run2_tokens.json")

# The second climb's page has a table view under its chart: side, step, minutes, $, images/s, checks.
src = open("/home/dev/local/hill2/report/index.html").read()
i = src.find("<th>side</th>")
states = {"torch.compile": [], "torch.vm": []}
for row in re.findall(r"<tr>(.*?)</tr>", src[i:src.find("</table>", i)], re.S):
    cells = [html.unescape(re.sub(r"<[^>]+>", "", c)) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
    if cells:
        states[cells[0]].append({"step": cells[1], "images_per_s": cells[4], "checks": cells[5]})
run2 = json.load(open(f"{OUT}/run2_tokens.json"))
for side, name in (("tc", "torch.compile"), ("vm", "torch.vm")):
    if len(states[name]) != len(run2[side]["points"]):
        raise SystemExit(f"{name}: {len(states[name])} states for {len(run2[side]['points'])} measurements")
    for s, p in zip(states[name], run2[side]["points"]):
        if s["images_per_s"] != f"{p['qps']:,.0f}":
            raise SystemExit(f"{name}: state {s} does not belong to the measurement of {p['qps']}")
json.dump({"tc": states["torch.compile"], "vm": states["torch.vm"]}, open(f"{OUT}/run2_states.json", "w"), indent=1)


def eager(run):
    values = [json.loads(line).get("eager_qps") for side in ("tc", "vm") for line in open(f"/home/dev/local/{run}/{side}/log.jsonl")]
    return statistics.median(v for v in values if v)


summary = {
    "run1": {
        "name": "First climb", "date": "2026-11-19", "budget_hours": 3,
        "engine": "torch.vm's first engine: graphs traced by its Python layer",
        "eager": eager("hill"),
        "tc": {"start": 2013, "best": 3973, "best_passing": 2641}, "vm": {"start": 784, "best": 4507, "best_passing": 4507},
        "stated": "start and best: the first page, 'In short' (2,013 -> 3,973 and 784 -> 4,507). Best passing every check: the six-hours page, "
                  "'In short' (torch.compile 2,641 at three hours, 71% below torch.vm's 4,507), whose checks were stricter than the first page's "
                  "probes (by those the fastest torch.compile state that passed did 2,781).",
        "page": "first-climb.html",
    },
    "run1b": {
        "name": "First climb, continued", "date": "2026-11-20", "budget_hours": 6,
        "engine": "the same engine, the same two agents, three more hours",
        "eager": eager("hill"),
        "tc": {"start": 2013, "best": 3973, "best_passing": 3634}, "vm": {"start": 784, "best": 4614, "best_passing": 4614},
        "stated": "the six-hours page, 'In short': torch.vm from 4,507 to 4,614, torch.compile nothing above 3,973; passing every check, "
                  "torch.compile from 2,641 to 3,634 (27% below torch.vm).",
        "page": "../two-compilers-six-hours/",
    },
    "run2": {
        "name": "Second climb", "date": "2026-11-20/21", "budget_hours": 6,
        "engine": "another engine than today's: torch.vm's graph compiler in Rust, which the pull request no longer contains; before the core refactoring",
        "eager": eager("hill2"),
        "tc": {"start": 1954, "best": 3551, "best_passing": 3015}, "vm": {"start": 1825, "best": 3384, "best_passing": 3218},
        "stated": "the second climb's page, 'In short': best recorded torch.compile 3,551, torch.vm 3,384; among states that pass every check "
                  "torch.vm 3,218, torch.compile 3,015. Six torch.compile rows were struck (their source failed a test of its side), 3,612 among them.",
        "page": "../two-compilers-rust-engine/",
    },
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
print("wrote", sorted(os.listdir(OUT)))
