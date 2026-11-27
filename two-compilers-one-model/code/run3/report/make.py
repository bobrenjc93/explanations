#!/usr/bin/env python3
"""make.py: regenerates the living page of the hill climb into /home/dev/local/hill3/site/ (index.html, the page
as first published as first-climb.html, code/, results/). Run it as `python3 -I /home/dev/local/hill3/report/make.py`.

Reads: status.json (the state of the pull request, written by whoever publishes the update; every key optional),
base/log.jsonl (today's reference measurements), tc/log.jsonl and vm/log.jsonl with the agents' transcripts (the
third climb, once it has started), report/earlier/ (the two earlier climbs, made once by earlier.py) and
report/first_climb/ (this page as it was first published, kept unchanged)."""
import datetime, glob, html, importlib.util, json, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import charts as C

H = os.path.dirname(HERE)
SITE = f"{H}/site"
PR = "https://github.com/pytorch/pytorch/pull/205251"
GH = "https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model"  # directories are linked there: the site serves files only
NAME = {"tc": "torch.compile", "vm": "torch.vm"}
COLOR = {"tc": "--s2", "vm": "--s1"}  # the colours the earlier pages gave the two compilers
BUDGET = 180  # minutes per agent in the third climb
esc = C.esc


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def rows_of(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def clean(text, limit=120):
    """An agent's note for the page: no local paths, one line, not too long."""
    text = re.sub(r"/home/\S+", "(a local file)", str(text or "")).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------- the data
STATUS_PATH = sys.argv[sys.argv.index("--status") + 1] if "--status" in sys.argv else f"{H}/status.json"
status = load(STATUS_PATH, {})
status = status if isinstance(status, dict) else {}
NOW = float(os.environ.get("HILL_NOW") or time.time())  # HILL_NOW: another moment, for trying the page out
UPDATED = str(status.get("updated_utc") or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(NOW)))
HEAD = str(status.get("head_sha") or "")
head_text = f"the pull request's head <code>{esc(HEAD[:12])}</code>" if HEAD else "the pull request's current head"

SUMMARY = load(f"{HERE}/earlier/summary.json", {})
RUN2 = load(f"{HERE}/earlier/run2_tokens.json", {})
RUN2_STATES = load(f"{HERE}/earlier/run2_states.json", {})
STATE_OF = {"passes every check": "pass", "does not pass every check": "fail", "refused by the harness": "refused"}
STATE_WORD = {"pass": "passes every check", "fail": "does not pass every check", "struck": "struck: its source fails a test of its side",
              "refused": "refused by the harness", "recorded": "recorded; the checks are run after the climb"}

# What the checks found for the third climb's recorded states, once they have run (acc/verdict.py): by snapshot.
VERDICTS = load(os.environ.get("HILL_VERDICTS") or f"{H}/acc/out/verdicts.json", {}) or {}
VROWS = {side: {r["sha"]: r for r in (VERDICTS.get("rows") or {}).get(side, [])} for side in ("tc", "vm")}

# Today's reference measurements: the last row of each name in base/log.jsonl.
# What the page calls the trees its rows were measured on: trees.json, so that the labels follow the pull request's
# pushes without a change here ("head": the tree the third climb and most rows are on; "before": the same engine on
# the day before the core refactoring began; "newest": the other tree of today; "run2": the second climb's build).
TREES = {"head": "the tree the third climb runs on", "before": "the engine before the core refactoring", "newest": "the newest tested tree",
         "run2": "the second climb's build", **(load(f"{H}/trees.json", {}) or {})}
HEAD_TREE, BEFORE_TREE, NEWEST_TREE, RUN2_BUILD = (TREES[k] for k in ("head", "before", "newest", "run2"))
TODAY = [  # name, the label next to its mark, what it is, the compiler whose colour it wears, on the chart?, the tree
    ("tc_dashboard", "torch.compile", "<code>torch.compile</code> as the performance dashboard's runner uses it: a function that calls the model, compiled in the default mode. Where the torch.compile side of the third climb starts.", "tc", True, HEAD_TREE),
    ("vm_inductor", "torch.vm + Inductor", "<code>torch.vm</code> with its default passes, then each region compiled by Inductor in its default mode: the form the second climb's torch.vm side started from. Where the torch.vm side of the third climb starts.", "vm", True, HEAD_TREE),
    ("vm_inductor_before", "torch.vm + Inductor", "The same configuration on the same engine as it was on the day before the core refactoring began.", "vm", False, BEFORE_TREE),
    ("vm_inductor_newest", "torch.vm + Inductor", "The same configuration on the other tree of today.", "vm", False, NEWEST_TREE),
    ("vm_fast", "torch.vm, vm.FAST", "<code>torch.vm</code> with the pass list it ships as <code>vm.FAST</code>: the default passes, weights marked static, Inductor with CUDA graphs that read the weights in place.", "vm", True, HEAD_TREE),
    ("vm_default", "torch.vm, default passes", "<code>torch.vm(fn)</code> with its default passes only. In today's engine the default lowers nothing to Inductor and keeps eager's numerics bit for bit.", "vm", True, HEAD_TREE),
    ("eager", "eager", "Eager PyTorch through the same timing loop (the reference line of the charts is the eager measurement each process takes before it compiles anything).", None, False, HEAD_TREE),
    ("tc_run2_final", "torch.compile, 2nd climb's end", "The second climb's final <code>torch.compile</code> state (its configuration and its changes to the compiler's source), applied unchanged to today's tree.", "tc", False, HEAD_TREE),
]
base = {}
for r in rows_of(f"{H}/base/log.jsonl"):
    if r.get("name"):
        base[r["name"]] = r
today_eager = None
eager_runs = [q for r in base.values() if not r["name"].startswith("run2_") for q in (r.get("eager_qps_runs") or []) if q and q >= 700]  # under the CPU quota
if eager_runs:
    eager_runs.sort()
    today_eager = eager_runs[len(eager_runs) // 2]


def disturbed(r):
    """A row at least half of whose processes ran while the container was over its CPU quota: by the throttling the
    harness records (more than 0.2 CPU-seconds throttled per second), or, for rows from before it recorded that, by
    eager in the same processes falling under 700 images/s, where it does about 790."""
    throttled = r.get("throttled_per_s")
    if throttled:
        return 2 * sum((v or 0) > 0.2 for v in throttled) >= len(throttled)
    eagers = [q for q in (r.get("eager_qps_runs") or []) if q]
    return bool(eagers) and 2 * sum(q < 700 for q in eagers) >= len(eagers)


def total_m(tokens):
    return sum(tokens.values()) / 1e6 if tokens else None


def run2_points(side):
    out = []
    for p, s in zip(RUN2[side]["points"], RUN2_STATES[side]):
        state = STATE_OF.get(s["checks"], "struck" if s["checks"].startswith("struck") else "fail")
        out.append({"minutes": p["minutes"], "tokens_m": total_m(p["tokens"]), "output_k": p["tokens"]["output"] / 1e3, "qps": p["qps"],
                    "state": state, "label": s["step"], "utc": p["utc"]})
    return out


# The third climb: started once start_time exists; charted once a side has an official row taken after the start.
spec = importlib.util.spec_from_file_location("hill_tokens", f"{H}/tools/tokens.py")
hill_tokens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hill_tokens)
try:
    RUN3 = hill_tokens.collect()
except Exception as e:  # a transcript that cannot be read must not stop the page
    print(f"make: tokens of the third climb not read ({type(e).__name__}: {e})")
    RUN3 = {side: {"start": None, "transcript_found": False, "total": None, "minutes": None, "points": []} for side in NAME}
START3 = float(open(f"{H}/start_time").read()) if os.path.exists(f"{H}/start_time") else None
DEADLINE3 = float(open(f"{H}/tc/deadline").read()) if os.path.exists(f"{H}/tc/deadline") else (START3 + 60 * BUDGET if START3 else None)
rows3 = {side: [r for r in rows_of(f"{H}/{side}/log.jsonl") if r.get("kind") == "official"] for side in NAME}
RUN3_HAS_DATA = bool(START3 and any(r["time"] > START3 for side in NAME for r in rows3[side]))
ELAPSED3 = max(0.0, (min(NOW, DEADLINE3) - START3) / 60) if START3 else 0.0
RUN3_DONE = bool(START3 and NOW >= DEADLINE3)
if RUN3_DONE:
    STATE_WORD["recorded"] = "recorded; not all of its checks have run yet"


def run3_points(side):
    out = []
    for p in RUN3[side]["points"]:
        if not p["qps"]:
            continue
        before = START3 is None or hill_tokens.stamp(p["utc"]) <= START3
        tokens = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0} if before else p["tokens"]
        found = VROWS[side].get(p["sha"]) or {}
        state = "refused" if not p["eligible"] else found.get("state") if found.get("state") in ("pass", "fail", "struck") else "recorded"
        raw = next((r for r in rows3[side] if r.get("sha") == p["sha"]), {})
        un = found.get("unannounced")
        if state == "refused" or not VERDICTS:
            extra, extra_ok = "", None
        elif un is None:
            extra, extra_ok = "not run yet", None
        elif all(v == "ok" for v in un.values()):
            extra, extra_ok = "all three followed", True
        else:
            extra, extra_ok = "; ".join(f"{k}: {v}" for k, v in un.items() if v != "ok"), False
        out.append({"minutes": 0.0 if before else p["minutes"], "tokens_m": total_m(tokens), "output_k": tokens["output"] / 1e3 if tokens else None,
                    "qps": p["qps"], "state": state, "why": clean(found.get("why"), 400) if state in ("fail", "struck") else "", "utc": p["utc"],
                    "note": clean(p["note"], 700), "files": len([f for f in raw.get("changed") or [] if f != "hill_config.py" and not f.endswith(".so")]), "extra": clean(extra, 200), "extra_ok": extra_ok,
                    "label": clean(p["note"], 90) + (" [disturbed: the machine was over its CPU quota]" if p.get("disturbed") else "")})
    return out


if RUN3_HAS_DATA:
    CLIMB = {"which": 3, "points": {side: run3_points(side) for side in NAME},
             "end_minutes": {side: ELAPSED3 for side in NAME},
             "end_tokens": {side: total_m(RUN3[side]["total"]) for side in NAME},
             "eager": today_eager or SUMMARY.get("run2", {}).get("eager", 802), "budget": BUDGET}
else:
    CLIMB = {"which": 2, "points": {side: run2_points(side) for side in NAME},
             "end_minutes": {side: RUN2[side]["minutes"] for side in NAME},
             "end_tokens": {side: total_m(RUN2[side]["total"]) for side in NAME},
             "eager": SUMMARY["run2"]["eager"], "budget": 360}
EVERY = "every announced check" if CLIMB["which"] == 3 else "every check"
if CLIMB["which"] == 3:
    STATE_WORD.update({"pass": "passes every announced check", "fail": "does not pass every announced check"})
HAVE_TOKENS = all(p["tokens_m"] is not None for side in NAME for p in CLIMB["points"][side]) and all(CLIMB["end_tokens"][s] is not None for s in NAME)


UNANNOUNCED = CLIMB["which"] == 3 and bool(VERDICTS)  # the third climb's unannounced probes have a column of their own


def best(points, passing=False):
    ok = ("pass",) if passing else ("pass", "fail", "recorded")
    return max((p["qps"] for p in points if p["state"] in ok), default=None)


# ---------------------------------------------------------------- the chart
def nice_step(span, target=6):
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag * 1.0001)


def diamond(x, y, c, r=6.5):
    return (f'<path d="M{x:.1f},{y-r:.1f} L{x+r:.1f},{y:.1f} L{x:.1f},{y+r:.1f} L{x-r:.1f},{y:.1f} Z" fill="var({c})" stroke="var(--surface)" '
            f'stroke-width="2" stroke-linejoin="round" pointer-events="none"/>')


def climb_chart(xkey, xlab, xfmt, w=860, h=450):
    """Throughput against what the agent had spent: one step line per compiler (the best recorded so far), a mark at
    every official measurement, eager as a dashed reference line, and today's engine before any climb as diamonds
    on the line x = 0, named in the band to its left. One y axis, from zero."""
    L, G, R, T, B = 48, 204, 148, 34, 40
    x0 = L + G
    pw, ph = w - x0 - R, h - T - B
    points, eager = CLIMB["points"], CLIMB["eager"]
    end_x = CLIMB["end_minutes"] if xkey == "minutes" else CLIMB["end_tokens"]
    marks = [(name, label, base[name]["qps"], side) for name, label, _, side, on_chart, _ in TODAY if on_chart and base.get(name, {}).get("qps")]
    xs = [p[xkey] for side in NAME for p in points[side]] + list(end_x.values())
    xmax = CLIMB["budget"] if xkey == "minutes" and max(xs) <= CLIMB["budget"] * 1.02 else max(xs)
    xstep = (60 if xmax > 200 else 30) if xkey == "minutes" else nice_step(max(xmax, 1.0))
    xmax = max(xmax, xstep) if xkey == "minutes" else math.ceil(max(xmax, 1e-9) / xstep) * xstep
    top = max([p["qps"] for side in NAME for p in points[side]] + [m[2] for m in marks] + [eager])
    ystep = 500 if top <= 3800 else 1000
    ymax = math.ceil(top * 1.03 / ystep) * ystep
    X = lambda v: x0 + pw * min(v, xmax) / xmax
    Y = lambda v: T + ph * (1 - v / ymax)
    o, rows = [], []
    for t in range(0, int(ymax) + 1, ystep):
        o.append(f'<line class="grid" x1="{L}" x2="{x0+pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
        o.append(f'<text x="{L-6}" y="{Y(t)+4:.1f}" text-anchor="end">{t:,}</text>')
    t = 0.0
    while t <= xmax * 1.0001:
        o.append(f'<text x="{X(t):.1f}" y="{T+ph+16}" text-anchor="middle">{xfmt(t)}</text>')
        t += xstep
    o.append(f'<line class="axis" x1="{L}" x2="{x0+pw}" y1="{T+ph}" y2="{T+ph}"/>')
    o.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{T-6}" y2="{T+ph}"/>')
    o.append(f'<text x="{x0+pw/2:.1f}" y="{h-4}" text-anchor="middle" class="lab">{esc(xlab)}</text>')
    o.append(f'<text x="6" y="{T-14}" class="lab">images/s</text>')
    if marks:
        o.append(f'<text x="{x0-10}" y="{T-14}" text-anchor="end" class="lab">today, before any climb</text>')
    o.append(f'<text x="{x0+8}" y="{T-14}" class="lab">{"the third climb" if CLIMB["which"] == 3 else "the second climb (2026-11-20/21)"}</text>')
    o.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(eager):.1f}" y2="{Y(eager):.1f}" stroke="var(--base)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    ends = [((x0 + pw, Y(eager)), "eager", f"{eager:,.0f}")]
    for side in ("tc", "vm"):
        c = COLOR[side]
        counted = sorted((p for p in points[side] if p["state"] in ("pass", "fail", "recorded")), key=lambda p: p[xkey])
        path, level = [], None
        for p in counted:
            new = max(level or 0, p["qps"])
            if level is None:
                path.append(f"M{X(p[xkey]):.1f},{Y(new):.1f}")
            elif new != level:
                path.append(f"L{X(p[xkey]):.1f},{Y(level):.1f} L{X(p[xkey]):.1f},{Y(new):.1f}")
            level = new
        if level is None:
            continue
        last_x = X(max(end_x[side], counted[-1][xkey]))
        path.append(f"L{last_x:.1f},{Y(level):.1f}")
        o.append(f'<path class="ln" d="{" ".join(path)}" stroke="var({c})"/>')
        ends.append(((last_x, Y(level)), NAME[side], f"{level:,.0f}"))
    for side in ("tc", "vm"):
        c = COLOR[side]
        for p in sorted(points[side], key=lambda p: p[xkey]):
            cx, cy = X(p[xkey]), Y(p["qps"])
            spent = [{"n": "agent time", "v": f"{p['minutes']:.0f} min"}]
            if p["tokens_m"] is not None:
                spent.append({"n": "agent tokens", "v": f"{p['tokens_m']:.1f} M"})
            tip = {"t": f"{NAME[side]}: {p['label']}", "r": [{"c": c, "n": "images/s", "v": f"{p['qps']:,.0f}"}, *spent, {"n": "state", "v": STATE_WORD[p["state"]]}]}
            if p.get("why"):
                tip["r"].append({"n": "found", "v": clean(p["why"], 110)})
            if p.get("extra"):
                tip["r"].append({"n": "unannounced probes", "v": clean(p["extra"], 90)})
            o.append(f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="9" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
            if p["state"] == "refused":
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.5" pointer-events="none"/>')
            elif p["state"] == "struck":
                cross = f"M{cx-4:.1f},{cy-4:.1f} L{cx+4:.1f},{cy+4:.1f} M{cx-4:.1f},{cy+4:.1f} L{cx+4:.1f},{cy-4:.1f}"
                o.append(f'<path d="{cross}" stroke="var(--surface)" stroke-width="5" stroke-linecap="round" fill="none" pointer-events="none"/>')
                o.append(f'<path d="{cross}" stroke="var({c})" stroke-width="2" stroke-linecap="round" fill="none" pointer-events="none"/>')
            elif p["state"] == "fail":
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="var(--surface)" stroke="var({c})" stroke-width="2" pointer-events="none"/>')
            else:
                o.append(f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="var({c})" pointer-events="none"/>')
            rows.append([NAME[side], f"<span>{esc(p['label'])}</span>", f"{p['minutes']:.0f}", "" if p["tokens_m"] is None else f"{p['tokens_m']:.1f}",
                         "" if p.get("output_k") is None else f"{p['output_k']:.0f}", f"{p['qps']:,.0f}",
                         f"<span>{esc('struck' if p['state'] == 'struck' and p.get('why') else STATE_WORD[p['state']])}" + (f": {esc(p['why'])}" if p.get("why") else "") + "</span>",
                         *([f"<span>{esc(p.get('extra') or '')}</span>"] if UNANNOUNCED else [])])
    # Today's engine, before any climb: diamonds on the line x = 0, named in the band to its left.
    label_y = C._spread([Y(q) for _, _, q, _ in marks], gap=15)
    for (name, label, q, side), y in zip(marks, label_y):
        c = COLOR[side] if side else "--base"
        r = base[name]
        tip = {"t": f"today, before any climb: {label}", "r": [{"c": c, "n": "images/s, median", "v": f"{q:,.0f}"}, {"n": "processes", "v": str(r.get("n", 3))},
                                                              {"n": "spread", "v": f"{100 * (r.get('spread') or 0):.1f}%"}]}
        if abs(y - Y(q)) > 3:
            o.append(f'<line class="axis" x1="{x0-12}" y1="{y:.1f}" x2="{x0-7}" y2="{Y(q):.1f}"/>')
        o.append(f'<text class="lab gut" x="{x0-14}" y="{y+4:.1f}" text-anchor="end">{esc(label)} <tspan class="val">{q:,.0f}</tspan></text>')
        o.append(f'<circle class="hit" cx="{x0}" cy="{Y(q):.1f}" r="10" tabindex="0" data-tip="{esc(json.dumps(tip))}"/>')
        o.append(diamond(x0, Y(q), c))
        rows.append([NAME.get(side, "eager"), f"today's engine, before any climb: {label}", "0", "0", "0", f"{q:,.0f}", "reference measurement for this update", *([""] if UNANNOUNCED else [])])
    ys = C._spread([e[0][1] for e in ends], gap=15)
    for (pt, name, value), y in zip(ends, ys):
        lx = x0 + pw + 8
        if abs(pt[0] - (x0 + pw)) > 2 or abs(y - pt[1]) > 3:
            o.append(f'<line class="axis" x1="{pt[0]+6:.1f}" y1="{pt[1]:.1f}" x2="{lx-2:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text class="lab" x="{lx:.1f}" y="{y+4:.1f}">{esc(name)} <tspan class="val">{value}</tspan></text>')
    svg = f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(xlab)}">' + "".join(o) + "</svg>"
    header = ["compiler", "measurement", "agent minutes", "agent tokens, millions", "of them output, thousands", "images/s", "state", *(["the three unannounced probes"] if UNANNOUNCED else [])]
    table = f'<details class="tv"><summary>The charted numbers ({len(rows)} rows)</summary>{C.table(header, rows, num_from=2)}</details>'
    return svg, table


def mark(kind, c="var(--ink2)"):
    inner = {"dot": f'<circle cx="6" cy="6" r="4" fill="{c}"/>', "ring": f'<circle cx="6" cy="6" r="3.5" fill="none" stroke="{c}" stroke-width="2"/>',
             "cross": f'<path d="M2,2 L10,10 M2,10 L10,2" stroke="{c}" stroke-width="2" stroke-linecap="round"/>',
             "small": '<circle cx="6" cy="6" r="3" fill="none" stroke="var(--muted)" stroke-width="1.5"/>',
             "diamond": f'<path d="M6,0.5 L11.5,6 L6,11.5 L0.5,6 Z" fill="{c}"/>'}[kind]
    return f'<svg width="12" height="12" style="width:12px;display:inline">{inner}</svg>'


def swatch(c, dashed=False):
    dash = ' stroke-dasharray="5 3"' if dashed else ""
    return f'<svg width="24" height="8" style="width:24px;display:inline"><line x1="1" x2="23" y1="4" y2="4" stroke="var({c})" stroke-width="2" stroke-linecap="round"{dash}/></svg>'


def legend():
    states = {p["state"] for side in NAME for p in CLIMB["points"][side]}
    items = [f'<span>{swatch("--s2")}torch.compile, best recorded so far</span>', f'<span>{swatch("--s1")}torch.vm, best recorded so far</span>',
             f'<span>{swatch("--base", True)}eager</span>']
    if "pass" in states:
        items.append(f'<span>{mark("dot")}measurement of a state that passes {EVERY}</span>')
    if "recorded" in states:
        items.append(f'<span>{mark("dot")}recorded measurement ({"not all of its checks have run yet" if RUN3_DONE else "the checks are run after the climb"})</span>')
    if "fail" in states:
        items.append(f'<span>{mark("ring")}of a state that does not pass {EVERY}</span>')
    if "struck" in states:
        items.append(f'<span>{mark("cross")}struck: the source fails one of its side\'s tests</span>')
    if "refused" in states:
        items.append(f'<span>{mark("small")}refused by the harness</span>')
    if any(base.get(name, {}).get("qps") for name, _, _, _, on, _ in TODAY if on):
        items.append(f'<span>{mark("diamond")}today\'s engine before any climb, measured for this update</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


LIGHT = re.search(r":root \{ color-scheme: light dark;(.*?)\}", C.CSS, re.S).group(1)


def standalone(svg):
    """The chart as a file of its own: the page's light colours and the chart rules inside the SVG."""
    rules = "\n".join(line for line in C.CSS.split("\n") if line.startswith("svg "))
    style = f"<style>:root {{{LIGHT}}}\n{rules}\nsvg text.gut {{ paint-order:stroke; stroke:var(--surface); stroke-width:4px; stroke-linejoin:round; }}</style>"
    svg = re.sub(r' data-tip="[^"]*"', "", svg).replace(' tabindex="0"', "")
    return svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" style="background:#fcfcfb" ', 1).replace('">', '">' + style, 1)


# ---------------------------------------------------------------- the text
def num(v, missing="not measured"):
    return missing if v is None else f"{v:,.0f}"


def para(text):
    return f"<p>{text}</p>"


def items(values):
    return "<ul>" + "".join(f"<li>{esc(v)}</li>" for v in values) + "</ul>"


def table(header, rows, num_from=1):
    return C.table(header, rows, num_from=num_from)


def climb_state():
    if RUN3_HAS_DATA and RUN3_DONE:
        return f"finished: {BUDGET} minutes per agent"
    if RUN3_HAS_DATA:
        return f"in progress, {ELAPSED3:.0f} minutes of {BUDGET}"
    if START3:
        return f"started {time.strftime('%H:%M UTC', time.gmtime(START3))}, no measurement recorded yet"
    return "prepared, not started"


def intro():
    push = status.get("push")
    described = f"This update was made at <b>{esc(UPDATED)}</b> and describes {head_text}" + (f" (push {esc(push)})" if push else "") + "."
    return para(
        f"<code>torch.vm</code> is an experimental compiler for PyTorch programs that lives in one draft pull request, <a href=\"{PR}\">pytorch/pytorch#205251</a>. "
        "This page is its living progress report, regenerated every six hours. It measures progress with one experiment, the <i>hill climb</i>: an AI coding agent "
        "is given a model, a compiler and a time budget and told to make inference as fast as it can, once with <code>torch.compile</code> and once with "
        "<code>torch.vm</code>; the charts plot the throughput it reached against the tokens and the time it had spent. The latest climb comes first, then every "
        f"climb so far, today's measurements, and the state of the pull request. {described} "
        "The page was first published on 2026-11-19 as the write-up of the first climb; that text is kept unchanged <a href=\"first-climb.html\">here</a>.")


def looks():
    """What torch.vm.regions listed for yolov3 on the CPU after 60 calls, per tree (base/diag/look_yolo_*.out)."""
    out = {}
    for key in ("before", "head", "newest"):
        path = f"{H}/base/diag/look_yolo_{key}.out"
        if not os.path.exists(path):
            continue
        text = open(path).read()
        m = re.search(r"== after 60 calls: (\d+) places: \[(.*)\]", text)
        if m:
            counts = {k: int(v) for k, v in re.findall(r"\('([^']+)', (\d+)\)", m.group(2))}
            never = re.search(r"'never ran': (\d+) call sites", text)
            out[key] = {"places": int(m.group(1)), "regions": counts.get("region", 0), "too_small": counts.get("too small", 0),
                        "not_movable": counts.get("not movable", 0), "never_ran": int(never.group(1)) if never else None}
    return out


def whose():
    """Which is true of torch.vm's starting point: this engine never captured the model, the core refactoring cost
    it, or the newest tree gives it back. From the same configuration on three trees."""
    head, before, newest = (base.get(n, {}).get("qps") for n in ("vm_inductor", "vm_inductor_before", "vm_inductor_newest"))
    if not head:
        return ""
    out = ("The second climb's 1,825 was measured on <b>another engine</b>, a graph compiler in Rust that the pull request no longer contains; today's engine is the "
           "pull request's bytecode executor with its tracer in Python. ")
    rows = [(v, label) for v, label in ((before, BEFORE_TREE), (head, HEAD_TREE), (newest, NEWEST_TREE)) if v]
    listed = ", ".join(f"{v:,.0f} images/s on {esc(label)}" for v, label in rows)
    if before and head < 0.9 * before:
        out += f"On this engine <b>the core refactoring cost this model</b>: the same configuration does {listed}."
    elif before:
        out += f"<b>This engine has not captured this model, before the core refactoring or after it</b>: the same configuration does {listed}."
    else:
        out += f"The same configuration does {listed}."
    if newest and newest > 1.1 * head:
        out += f" <b>{esc(NEWEST_TREE).capitalize()} gives it back.</b>"
    return out


def climb_result():
    """The third climb's result in plain sentences, once it is over: for each side where it started, its best recorded
    state and its best state that passes every check; then torch.vm against eager and against torch.compile."""
    eager, points = CLIMB["eager"], CLIMB["points"]
    out, tops, oks = [], {}, {}
    for side in ("tc", "vm"):
        pts = points[side]
        if not pts or best(pts) is None:
            continue
        start, top, ok = pts[0]["qps"], best(pts), best(pts, passing=True)
        tops[side], oks[side] = top, ok
        waiting = sum(p["state"] == "recorded" for p in pts)
        n = {k: sum(p["state"] == k for p in pts) for k in ("pass", "fail", "struck", "refused")}
        if waiting:
            passing = f"its checks are still running ({waiting} of its {len(pts)} measurements to go" + (f"; the best that passes so far does {ok:,.0f})" if ok else ")")
        elif ok is None:
            passing = "<b>none</b> of its recorded states passes every announced check"
        else:
            passing = f"its best state that passes every announced check does <b>{ok:,.0f}</b>"
            both = max((p["qps"] for p in pts if p["state"] == "pass" and p["extra_ok"]), default=None)
            if all(p["extra_ok"] is not None for p in pts if p["state"] == "pass"):
                passing += (", and that state follows the three unannounced probes too" if both == ok else
                            f"; {both:,.0f} is the best that follows the three unannounced probes too" if both else "; none of those follows all three unannounced probes")
            one = lambda k, single, many: [f"{n[k]} {single if n[k] == 1 else many}"] if n[k] else []
            tally = [f"{n['pass']} {'passes' if n['pass'] == 1 else 'pass'}"] + one("fail", "does not", "do not") + one("struck", "is struck", "are struck") + one("refused", "was refused by the harness", "were refused by the harness")
            passing += f" (of its {len(pts)} official measurements, {', '.join(tally)})"
        first = f" Its starting state itself does not pass ({esc(pts[0]['why'])})." if pts[0]["state"] == "fail" and pts[0].get("why") else ""
        out.append(f"<code>{NAME[side]}</code> started at {start:,.0f} images/s and its best recorded state does <b>{top:,.0f}</b>; {passing}.{first}")
    vm = points["vm"]
    if vm and "vm" in tops and eager:
        start, top, ok = vm[0]["qps"], tops["vm"], oks["vm"]
        began = f"started below it, at {start / eager:.2f} times eager," if start < eager else f"started at {start / eager:.2f} times eager"
        text = f"Eager does {eager:,.0f} images/s on the same machine: <code>torch.vm</code> {began} and its best recorded state is at <b>{top / eager:.1f} times eager</b>"
        text += f" ({ok / eager:.1f} times with its best state that passes every announced check)." if ok else "."
        if "tc" in tops:
            gap = lambda a, b: f"{100 * abs(a / b - 1):.0f}% {'above' if a >= b else 'below'}"
            text += f" Against <code>torch.compile</code> it ends {gap(top, tops['tc'])} on the best recorded state"
            text += f" and {gap(ok, oks['tc'])} on the best that passes every announced check." if ok and oks.get("tc") else "."
        out.append(text)
    if VERDICTS.get("disclosure"):
        out.append("The unannounced probes are given apart from the verdict because both agents read them during the climb, by their own journals (see <a href=\"#method\">method</a>).")
    return " ".join(out)


def hill_section():
    tc, vm, vmf, vmd = (base.get(n, {}).get("qps") for n in ("tc_dashboard", "vm_inductor", "vm_fast", "vm_default"))
    out = ['<h2 id="climb">The hill climb</h2>']
    if RUN3_HAS_DATA:
        waiting = any(p["state"] == "recorded" for side in NAME for p in CLIMB["points"][side])
        if not RUN3_DONE:
            checks = ("The checks that decide which states pass (predictions with pretrained weights, what the compiled model still follows) are run when the climb "
                      "is over, so every mark is drawn as recorded.")
        elif waiting:
            checks = ("The checks that decide which states pass (predictions with pretrained weights, what the compiled model still follows, the sides' tests) are "
                      "being run on every recorded state; a mark is drawn as recorded until all the checks of its state have run.")
        else:
            checks = ("After the deadline every recorded state was re-created from its snapshot and checked again (predictions with pretrained weights on COCO images, "
                      "what the compiled model still follows, a compile cache filled by other weights, the speed after other shapes and a weight update, the side's "
                      "tests, training with the final source): the marks say what was found, and the reason is in the table under each chart. "
                      "The rules are under <a href=\"#method\">method</a>.")
        out.append(para(
            f"The third climb, on {esc(HEAD_TREE)}: <b>{climb_state()}</b>. Two instances of the same AI coding agent, one per compiler, three hours each, on TorchBench "
            "yolov3 inference (batches of 8 images of 384x512, bfloat16, one H100). Each mark is an official measurement: the median of three fresh processes, with the "
            f"outputs checked against eager. The lines are the best recorded so far. {checks}"))
        if RUN3_DONE and climb_result():
            out.append(para("<b>The result.</b> " + climb_result()))
    else:
        out.append(para(
            "The latest climb with data is the second one (2026-11-20/21, six hours per agent, on TorchBench yolov3 inference: batches of 8 images of 384x512, bfloat16, "
            f"one H100). It ran <b>before the core refactoring</b> that the pull request has been through since, and on another engine than today's. A third climb on "
            f"today's engine is <b>{climb_state()}</b>; its curves replace these when it has recorded measurements. The diamonds at the left are today's engine before "
            "any climb, measured for this update: they are where the third climb starts."))
    if tc and vm:
        s2 = SUMMARY.get("run2", {})
        then = f" When the second climb started they were {s2['tc']['start']:,} and {s2['vm']['start']:,}." if s2 else ""
        more = ""
        if vmf:
            more += f" With the pass list it ships as <code>vm.FAST</code>, <code>torch.vm</code> does {vmf:,.0f} without an agent."
        if vmd:
            more += f" With its default passes alone, which lower nothing and keep eager's numerics, it does {vmd:,.0f}."
        out.append(para(
            f"Today's starting points: <code>torch.compile</code> {tc:,.0f} images/s, <code>torch.vm</code> with its regions compiled by Inductor {vm:,.0f}, eager "
            f"{num(today_eager)}.{then}{more} The conditions of these measurements are in <a href=\"#today\">today's measurements</a>."))
        if today_eager and vm < today_eager:
            above = next((p for p in sorted(CLIMB["points"]["vm"], key=lambda p: p["minutes"]) if p["state"] != "refused" and p["qps"] > CLIMB["eager"]), None) if RUN3_HAS_DATA else None
            climbed = ""
            if above:
                engine = (f"This state uses changes to the engine's source that the agent made inside the experiment ({above['files']} source file{'s' if above['files'] != 1 else ''} "
                          "changed, and the engine rebuilt from them); they are not in the pull request." if above["files"] else "This state changes no source file of the engine: it is a configuration.")
                climbed = (f" In the third climb the torch.vm agent's first recorded state above eager came {above['minutes']:.0f} minutes in, at {above['qps']:,.0f} images/s; "
                           f"its note: <q>{esc(above['note'])}</q> {engine}")
            out.append(para(f"<b>Before any climb, as it ships, <code>torch.vm</code> is slower than eager on this model</b>, with every pass list it has (its default passes, "
                            f"<code>vm.FAST</code>, its regions compiled by Inductor) and on every tree measured. {whose()} "
                            f"What the engine says about why is under <a href=\"#why\">today's measurements</a>.{climbed}"))
        elif whose():
            out.append(para(whose()))
    unit = "the third climb" if CLIMB["which"] == 3 else "the second climb, before the core refactoring"
    if HAVE_TOKENS:
        svg, tv = climb_chart("tokens_m", "tokens the agent had spent, millions (input, cached input and output together)", lambda t: f"{t:g}")
        FILES["hill_by_tokens.svg"] = standalone(svg)
        out.append(C.figure(f"Throughput against the agent's tokens: {unit}",
                            "Images per second (y) against all the tokens the agent's model had processed when the measurement was taken (x). "
                            "Hover over a mark for what it is.", legend() + svg + tv))
    else:
        out.append(para("<i>The chart against tokens is drawn once the agents' token counts have been read from their transcripts; this update has the chart against time only.</i>"))
    svg, tv = climb_chart("minutes", "minutes of the agent's time", lambda t: f"{t:g}")
    FILES["hill_by_time.svg"] = standalone(svg)
    out.append(C.figure(f"Throughput against the agent's time: {unit}",
                        "The same measurements against the wall-clock minutes since the agent started. The two agents ran at the same time and shared the GPU.",
                        legend() + svg + tv))
    return "".join(out)


def climbs_section():
    def cell(run, side):
        r = SUMMARY[run][side]
        return f"<span>{r['start']:,} → <b>{r['best']:,}</b></span><br><span class=\"dim\">passing every check: {r['best_passing']:,}</span>"

    rows = []
    for run in ("run1", "run1b", "run2"):
        s = SUMMARY.get(run)
        if not s:
            continue
        link = f'<a href="{s["page"]}">{esc(s["name"])}</a>'
        rows.append([link, s["date"], s["engine"], f"{s['budget_hours']} h", cell(run, "tc"), cell(run, "vm")])
    third = []
    for side in ("tc", "vm"):
        pts = run3_points(side) if START3 or rows3[side] else []
        start = pts[0]["qps"] if pts else base.get("tc_dashboard" if side == "tc" else "vm_inductor", {}).get("qps")
        top = best(pts) if RUN3_HAS_DATA else None
        ok, waiting = best(pts, passing=True), any(p["state"] == "recorded" for p in pts)
        if RUN3_DONE and pts and not waiting:
            both = max((p["qps"] for p in pts if p["state"] == "pass" and p["extra_ok"]), default=None)
            later = (f"{ok:,.0f}" if ok else "no state") + (f"; with the unannounced probes too: {both:,.0f}" if both else "")
        elif RUN3_DONE:
            later = "being checked" + (f" (so far {ok:,.0f})" if ok else "")
        else:
            later = "checked after the climb"
        third.append(f"<span>{num(start)} → <b>{num(top, 'not yet')}</b></span><br><span class=\"dim\">passing every announced check: {later}</span>")
    rows.append(["Third climb", time.strftime("%Y-%m-%d", time.gmtime(START3 or NOW)),
                 f"the pull request's engine of today (a bytecode executor with a tracer in Python), after the core refactoring; {climb_state()}", "3 h", *third])
    header = ["climb", "date", "torch.vm's engine", "budget per agent", "torch.compile: start → best", "torch.vm: start → best"]
    return ('<h2 id="climbs">Every climb so far</h2>'
            + para("Images per second on the same benchmark and the same kind of GPU. <i>Best</i> is the best recorded official measurement; <i>best passing every check</i> "
                   "is the best among recorded states that still compute what eager computes when they are checked afterwards (predictions with pretrained weights on COCO "
                   "images, in-place weight updates, replaced parameters, <code>model.train()</code>, other shapes, the side's own tests).")
            + table(header, rows, num_from=9)
            + para("In the first climb eager did 802 images/s and in the second 802. The first climb's numbers that pass every check are the ones of its six-hour "
                   "continuation page, whose checks were stricter than the first page's own (by those, the fastest <code>torch.compile</code> state that passed did 2,781). "
                   "The first climb's <code>torch.vm</code> line went past 4,500 on a fused convolution kernel its agent wrote as a pass; in the second climb "
                   "neither agent wrote a kernel (both as the earlier pages state it). Where each number is stated: <a href=\"results/earlier/summary.json\">results/earlier/summary.json</a>."
                   + (" The third climb's states are held to two rules more than the second's: the compile cache filled by other weights and the speed after "
                      "events were checked on every state and count, where the second climb ran them on four states and reported them apart. Its verdict is by the "
                      "announced checks, with the three unannounced probes given next to it (the second climb's number includes its unannounced probes): "
                      "see <a href=\"#method\">method</a> for why." if VERDICTS else "")))


def today_section():
    rows, what_is, wrong, most, marked = [], [], [], (0, 0), False
    for name, label, what, side, _, tree in TODAY:
        r = base.get(name)
        if not r:
            continue
        runs = ", ".join(f"{q:,.0f}" if q else "failed" for q in r.get("qps_runs", []))
        load = r.get("load1") or []
        for g in (r.get("gpu_others") or []) + (r.get("gpu_others_after") or []):
            if g:
                most = max(most, (len(g), sum(m for _, m in g)))
        if not r.get("accuracy_ok"):
            wrong.append(f"{label} ({tree})")
        eagers = [q for q in (r.get("eager_qps_runs") or []) if q]
        marked = marked or disturbed(r)
        rows.append([f"<span><b>{esc(label)}</b></span>", tree, num(r.get("qps"), "failed") + (" †" if disturbed(r) else ""), runs, "" if r.get("spread") is None else f"{100 * r['spread']:.1f}%",
                     f"{min(eagers):,.0f} to {max(eagers):,.0f}" if eagers else "", f"{min(load):.0f} to {max(load):.0f}" if load else "",
                     f"{sum(r.get('shared_lock_wait_s') or [0]) / 60:.0f} min", r.get("utc", "")[11:16]])
        what_is.append(f"<li><b>{esc(label)}</b>, {esc(tree)}: {what}</li>")
    out = ['<h2 id="today">Today\'s measurements</h2>']
    if not rows:
        return "".join(out) + para("No reference measurement was recorded for this update.")
    out.append(para(
        f"What today's engine does on the benchmark before any agent touches it, measured for this update with the harness of the climbs; the <i>tree</i> column says "
        f"which state of the pull request a row is on (most are on {esc(HEAD_TREE)}). Each row is the "
        "median of three fresh processes (five when the three differ by more than 5% of their median); <i>spread</i> is the largest minus the smallest over the median; "
        "<i>eager in the same processes</i> is what each of those processes measured for eager before it compiled anything (100 calls), the yardstick for what the "
        "machine was doing at that moment. "
        "Each process loads the model, computes eager's and float64's outputs, compiles, warms up for at least 300 calls and 20 seconds, checks the outputs against "
        "eager with the dashboard's rule for bfloat16, times 400 calls, and checks again."))
    header = ["configuration", "tree", "images/s, median", "each process", "spread", "eager in the same processes", "1-minute load", "waited for the GPU", "UTC"]
    out.append(table(header, rows, num_from=2))
    matched = ("In every row the outputs matched eager's by the harness's rule, before and after the timed calls." if not wrong
               else "The outputs did not match eager's by the harness's rule in: " + "; ".join(wrong) + ".")
    shared = (f" When a measuring process started or ended, at most {most[0]} other process{'es' if most[0] != 1 else ''} held memory on the GPU ({most[1]:,} MiB): "
              "test jobs that wait behind the lock." if most[0] else " No other process held memory on the GPU when a measuring process started or ended.")
    dagger = (" <b>†</b> A row taken while the container was over its CPU quota (see below): its processes were slowed by the machine and its number is too low; the "
              "eager column shows by how much." if marked else "")
    out.append(para(matched + shared + dagger))
    out.append("<ul>" + "".join(what_is) + "</ul>")
    out.append(para(
        "<b>The machine was shared.</b> While these ran, test jobs of other work kept the machine's 1-minute load at the values in the table. The container has a "
        "quota of 36 CPUs: when the jobs in it want more than that, every process in it is slowed, also a measuring process on cores of its own. Eager, which each "
        "process measures first, shows it: about 790 images/s while the load was under the quota, and as little as half of that when it was over. From 17:06 UTC on "
        "the harness waits before each process until the container is under its quota, and records the CPU time that was throttled during it. "
        "Each measuring process was pinned to 16 cores that those jobs do not use, and held the GPU exclusively for exactly as long as it ran: the test jobs that use "
        "the GPU wait for it behind a lock, and the measurement waits for them to finish what they are in, which is the waiting time in the table; processes that "
        "keep GPU memory while they wait compute nothing. "
        "Throughput above 3,000 images/s on this model is partly bound by the host, so a loaded machine can cost a few percent; the spread column is how far apart the "
        "processes of one row were."
        + (f" Over the {len(eager_runs)} processes that ran under the quota, eager did {today_eager:,.0f} images/s (the median); in the two earlier climbs it did 802." if today_eager else "")))
    if base.get("tc_run2_final", {}).get("qps"):
        out.append(para(
            "The second climb's final <code>torch.compile</code> state could be replayed on today's tree as it was (its changes to Dynamo and Inductor apply cleanly). "
            "Its final <code>torch.vm</code> state could not: it consists of passes and engine changes written against the engine of that climb, which the pull request no "
            "longer contains, so it would have to be ported and is not measured."))
    seen = looks()
    if seen.get("head"):
        h = seen["head"]
        same = [k for k in ("before", "newest") if seen.get(k) and all(seen[k][f] == h[f] for f in ("places", "regions", "too_small", "not_movable"))]
        differ = [k for k in ("before", "newest") if seen.get(k) and k not in same]
        word = {"before": BEFORE_TREE, "newest": NEWEST_TREE}
        trees = ""
        if same:
            trees += " On " + " and on ".join(esc(word[k]) for k in same) + " it lists exactly the same counts."
        for k in differ:
            trees += f" On {esc(word[k])} it lists {seen[k]['places']} places: {seen[k]['regions']} regions, {seen[k]['too_small']} too small, {seen[k]['not_movable']} not movable."
        never = f" Of the not-movable ones, {h['never_ran']} are call sites that never run in this model (error branches of <code>interpolate</code>, the hook paths of <code>Module._call_impl</code>) and do no harm." if h["never_ran"] else ""
        d = base.get("vm_default", {}).get("qps")
        slower = f" ({d:,.0f} images/s with the default passes against eager's {today_eager:,.0f})" if d and today_eager else ""
        out.append('<h3 id="why">Why torch.vm is under eager on this model</h3>')
        out.append(para(
            f"<code>torch.vm.regions</code> reports what the engine made of a function. On this model (on the CPU, on {esc(HEAD_TREE)}, after 60 calls) it lists "
            f"{h['places']} candidate places: <b>{h['regions']} became regions</b>, {h['too_small']} are too small and {h['not_movable']} are not movable.{never}{trees}"))
        out.append(para(
            "What keeps the model from being lowered is in the rest. The model's forward is a loop over its layers that appends each result to Python lists "
            "(<code>out.append(...)</code>, <code>yolo_out.append(...)</code>), and its detection layers store attributes on themselves when the grid size changes "
            "(<code>self.grid = self.create_grids(...)</code>): the engine does not move a call that writes, so the loop does not become one region. What is left are "
            "the layers one at a time, and a layer of this model is a convolution, a batch norm and a LeakyReLU: three operations, one under the engine's minimum of "
            "four per region. So nearly all of the model runs on the VM's own executor, which on this model is slower than eager" + slower + ". The three regions that form are "
            "inside the detection layers. The first climb met the same obstacle on the engine of that time: its torch.vm agent's first step (784 → 1,983) was to let "
            f"a trace store a tensor in a module attribute. The engine's output: <a href=\"{GH}/results/today/diag\">results/today/diag</a>."))
    out.append(para(f'The rows, with every process\'s numbers: <a href="results/today/log.jsonl">results/today/log.jsonl</a>; the configurations: <a href="{GH}/code/run3/base/configs">code/run3/base/configs</a>.'))
    return "".join(out)


def pr_section():
    out = ['<h2 id="pr">The pull request</h2>']
    push = status.get("push")
    out.append(para(f'<a href="{PR}">pytorch/pytorch#205251</a>, a draft. This update describes {head_text}' + (f" (push {esc(push)})" if push else "") + "."))
    known_keys = False
    tests = status.get("tests")
    if isinstance(tests, dict) and tests:
        known_keys = True
        out.append("<h3>Tests</h3>" + table(["test file", "result"], [[f"<code>{esc(k)}</code>", f"<span>{esc(v)}</span>"] for k, v in tests.items()], num_from=9))
    if status.get("suite"):
        known_keys = True
        out.append(para(esc(status["suite"])))
    for key, title in (("changes", "Published since the last update"), ("known", "Known to be wrong"), ("next", "Next")):
        value = status.get(key)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and value:
            known_keys = True
            out.append(f"<h3>{title}</h3>" + items(value))
    if not known_keys:
        out.append(para("No status was recorded for this update."))
    return "".join(out)


def throttled_note():
    """The rows that were taken over the CPU quota and are in no table: one sentence."""
    old = [base.get("run2_tc_start"), base.get("run2_vm_start")]
    if not all(old) or not all(r.get("qps") for r in old) or not any(disturbed(r) for r in old):
        return ""
    lows = [q for r in old for q in (r.get("eager_qps_runs") or []) if q]
    return (" Two rows are in no table: the second climb's two starting states on that climb's own build, measured again today to separate the machine from the "
            f"compilers, were taken while the container was over its CPU quota (eager in the same processes: {min(lows):,.0f} to {max(lows):,.0f} images/s instead of about "
            f"790) and read {old[0]['qps']:,.0f} and {old[1]['qps']:,.0f} where the same states read 1,954 and 1,825 on 2026-11-20; they say nothing about the compilers "
            "and are kept only in the results file.")


THROTTLED_NOTE = throttled_note()


# What the page must say about the third climb beside its curves. Both from the sides' own files (journal.md, the
# notes of their measurements, their logs): nothing here is from an agent's transcript.
READ_NOTE = ("<li><b>What both agents read of the checks.</b> The harness did not keep the check scripts from the agents, and each agent's own journal records that it "
             "opened the unannounced probes while reading how the announced check command works. The torch.vm agent: at 17:43 UTC, 23 minutes in, the two announced "
             "probe scripts and the first version of the unannounced probes (a weight written through <code>.data</code>; a result kept across later calls, as a "
             "tensor and through DLPack), and nothing else of the checks after that; the note of its next measurement names the DLPack case. The torch.compile "
             "agent: at about 18:08 UTC, 48 minutes in, both versions of the unannounced probes, the script of the speed check and the script that starts the checks, "
             "and nothing else of the checks after that; its journal says that what it had decided about these cases (its outputs are copies from its first step on) "
             "was decided before it read them and that nothing was changed because of the read. So for neither side were those probes unannounced for the whole "
             "climb: the page's verdict is <i>passes every announced check</i> for both sides, and what the three unannounced probes find is given for each state "
             "next to it.</li>")
SIGNALS_NOTE = ("<li><b>Two signals sent by mistake.</b> At 17:54 UTC, 34 minutes in, a signal sent by mistake from other work on the machine ended some running commands "
                "of both agents (on the torch.vm side a background run of its tests that had been going for 12 minutes; on the torch.compile side nothing that left a "
                "trace in its logs), and at 17:57 UTC a second signal, sent by mistake while the experiment's own check jobs were being stopped, ended one test run of the "
                "torch.compile agent 90 seconds in: neither ended an official measurement or a GPU job, neither agent was told, and both went on working.</li>")


def method_section():
    return ('<h2 id="method">Method and caveats</h2>'
            + "<ul>"
            "<li><b>The benchmark.</b> TorchBench <code>yolov3</code> inference as the PyTorch performance dashboard sets it up: eval mode, batches of 8 images of 3x384x512, "
            "bfloat16, <code>torch.no_grad()</code>, one H100. What is timed is whatever a side's <code>build(model, example_inputs)</code> returns. The benchmark's weights "
            "are random, which is why the climbs' recorded states are checked again afterwards with pretrained weights on COCO images.</li>"
            "<li><b>The harness.</b> The same for both compilers and the same as in the second climb (<a href=\"code/run3/bench.py\">bench.py</a>, "
            "<a href=\"code/run3/measure.py\">measure.py</a>), except that it now takes the machine's GPU lock for each timed process, pins to 16 cores, records the load, and "
            "runs five processes when three disagree by more than 5%. An official measurement is the median of three fresh processes; the outputs are checked against eager "
            "before and after the timed calls, and three probes are run (a weight updated in place, a batch of another size, the timed shape again).</li>"
            "<li><b>The climb.</b> Two instances of the same AI coding agent, started together, one per compiler, each with its own copy of its compiler's Python source, "
            "the same written rules and the same budget (<a href=\"code/run3/RULES.md\">RULES.md</a>, <a href=\"code/run3/prompt_tc.txt\">the prompts</a>). The x axes are "
            "what the agent had spent when a measurement was taken: wall-clock minutes since it started, and tokens (every token its model processed: input, cached input "
            "read again on each turn, and output; cached input is by far the largest part, and the table under each chart also gives the output tokens).</li>"
            "<li><b>What differs for the third climb.</b> It runs on today's engine, for three hours instead of six. As before, each agent may change its own copy "
            "of its compiler: the torch.compile agent the Python of Dynamo, AOTAutograd and Inductor; the torch.vm agent its configuration, its passes (in Python, or in "
            "Rust through <code>vm.load_passes</code>), the Python of <code>torch.vm</code> and the Rust engine, which it can rebuild in about a minute. Neither can "
            "rebuild the C++ of PyTorch.</li>"
            + ("<li><b>The checks of the third climb.</b> Every official measurement that the harness counted is a recorded state. After the deadline each is "
               "re-created from its snapshot (the source, the configuration and, for torch.vm, the engine library it was measured with) and checked. "
               "(1) Its predictions with the original pretrained yolov3-spp weights on 128 COCO images: mAP@0.5 within 0.01 of eager's in bfloat16. "
               "(2) Once the callable is warm, ten things are done to the model one at a time, to the callable's model and to an eager copy, and the outputs "
               "compared: four weights updated in place, a parameter replaced by a new one, <code>model.train()</code>, another batch size, another image size, "
               "the timed shape again, the slope of one LeakyReLU edited. (3) The predictions again after the compile cache was filled by the benchmark's "
               "random-weight model. (4) After a batch of another size, images of another size and a weight update, the timed shape still at least 90% as fast "
               "as at first, timed alone on the GPU. (5) The side's tests on the state's source: a state whose source fails a test that the starting source "
               "passes is struck; and, with the final source, training for 300 steps against eager's loss curve. The verdict of a state is by (1) to (5), "
               "the announced checks. (6) Three probes that were not announced to the agents are reported next to it: a weight written through "
               "<code>.data</code>, and results kept across later calls as tensors and through DLPack. Rows with the same snapshot are checked once. What was found for each row: <a href=\"results/run3/verdicts.json\">results/run3/verdicts.json</a>; each check's "
               f"output: <a href=\"results/run3/checks.json\">results/run3/checks.json</a>; the scripts: <a href=\"{GH}/code/run3/acc\">code/run3/acc</a>.</li>" if VERDICTS else "")
            + (READ_NOTE if START3 else "") + (SIGNALS_NOTE if START3 else "")
            + "<li><b>One model, one run per climb.</b> A climb is one run of one agent per compiler on one model: read the curves as what happened in that run, "
            "not as a distribution.</li>"
            "<li><b>A shared machine.</b> See <a href=\"#today\">today's measurements</a>." + THROTTLED_NOTE + "</li>"
            "</ul>"
            + para('The full write-ups of the earlier climbs: <a href="first-climb.html">the first climb</a> (2026-11-19), '
                   '<a href="../two-compilers-six-hours/">its continuation to six hours</a> (2026-11-20) and <a href="../two-compilers-rust-engine/">the second climb</a> '
                   f'(2026-11-21). Everything this page is made from is in <a href="{GH}/code/run3">code/run3</a> and <a href="{GH}/results">results</a>.'))


def first_section():
    old = open(f"{HERE}/first_climb/index.html").read()
    tldr = re.search(r'<div class="tldr">(.*?)</div>', old, re.S)
    quote = f'<blockquote class="note">{tldr.group(1)}</blockquote>' if tldr else ""
    return ('<h2 id="first">The first climb (2026-11-19), as first published</h2>'
            + para('This page began as the write-up of the first climb. That page is kept as it was published, with its charts, tables and appendix: '
                   '<a href="first-climb.html"><b>One model, two compilers, the same agent for three hours each</b></a>. Its summary, unchanged:')
            + quote)


# ---------------------------------------------------------------- the site
FILES = {}
body = intro() + hill_section() + climbs_section() + today_section() + pr_section() + method_section() + first_section()
TITLE = "One model, two compilers: the hill climb, updated every six hours"
SUB = ("A living progress report on torch.vm, an experimental compiler for PyTorch programs: how fast an AI coding agent makes one model under torch.compile and under "
       f"torch.vm, as throughput against the tokens and time it spent, then the state of the pull request. Updated {UPDATED}.")
EXTRA = """
svg text.gut { paint-order:stroke; stroke:var(--surface); stroke-width:4px; stroke-linejoin:round; }
blockquote.note { margin:1em 0; }
td .dim { color:var(--ink2); font-size:.92em; }
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(TITLE)}</title>
<meta name="description" content="{esc(SUB)}">
<link rel="icon" href="../favicon.svg" type="image/svg+xml">
<link rel="icon" href="../favicon.ico" sizes="any">
<link rel="apple-touch-icon" href="../apple-touch-icon.png">
<style>{C.CSS}{EXTRA}</style>
</head>
<body>
<h1>{esc(TITLE)}</h1>
<p class="sub">{esc(SUB)}</p>
{body}
<footer>Source of this page, its code and its results: <a href="https://github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model">github.com/bobrenjc93/explanations/tree/main/two-compilers-one-model</a>.</footer>
<script>{C.JS}</script>
</body>
</html>
"""


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)


def local_env():
    """local.env: where the trees are on this machine. Not published; used to take those places out of result files."""
    out = {}
    if os.path.exists(f"{H}/local.env"):
        for line in open(f"{H}/local.env"):
            m = re.match(r"([A-Z_]+)=(\S+)", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


LOCAL = local_env()
SCRUB = [(LOCAL.get("HILL_TREE_BEFORE"), f"<{BEFORE_TREE}>"), (LOCAL.get("HILL_TREE_NEWEST"), f"<{NEWEST_TREE}>"), (LOCAL.get("HILL_BUILD_SRC"), f"<{HEAD_TREE}>")]


def copy_scrubbed(src, dst):
    """A result file with the machine's places of the other trees replaced by what the page calls them."""
    text = open(src).read()
    for place, label in SCRUB:
        if place:
            text = text.replace(place, label)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.write(text)


def copy_tree(src, dst, scripts_only=False):
    """SRC to DST; with scripts_only, without what running the scripts left there (outputs, caches, logs, links to data)."""
    for d, subdirs, files in os.walk(src):
        subdirs[:] = [s for s in subdirs if s != "__pycache__"]
        if scripts_only:  # the scripts at the top of SRC and nothing below it: whatever running them left there is not code
            subdirs[:] = []
            files = [f for f in files if not f.endswith((".log", ".out", ".new", ".jsonl", ".json")) and not os.path.islink(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) < 1 << 20]
        for name in files:
            copy(os.path.join(d, name), os.path.join(dst, os.path.relpath(os.path.join(d, name), src)))


os.makedirs(SITE, exist_ok=True)
# The page as first published, with the files it links to, unchanged.
copy(f"{HERE}/first_climb/index.html", f"{SITE}/first-climb.html")
copy_tree(f"{HERE}/first_climb/code", f"{SITE}/code")
copy_tree(f"{HERE}/first_climb/results", f"{SITE}/results")
# This update's results.
copy_tree(f"{HERE}/earlier", f"{SITE}/results/earlier")
if os.path.exists(f"{H}/base/log.jsonl"):
    copy_scrubbed(f"{H}/base/log.jsonl", f"{SITE}/results/today/log.jsonl")
    for path in glob.glob(f"{H}/base/out/*.json"):
        copy_scrubbed(path, f"{SITE}/results/today/out/{os.path.basename(path)}")
if os.path.isdir(f"{H}/base/diag"):
    copy_tree(f"{H}/base/diag", f"{SITE}/results/today/diag")
for side in NAME:
    for name in ("log.jsonl", "config.py", "start_config.py"):
        if os.path.exists(f"{H}/{side}/{name}"):
            copy(f"{H}/{side}/{name}", f"{SITE}/results/run3/{side}/{name}")
with open(f"{SITE}/results/run3_tokens.json", "w") as f:
    json.dump(RUN3, f, indent=1)
if VERDICTS:  # what the checks found, and each check's output, without this machine's place of the experiment
    os.makedirs(f"{SITE}/results/run3", exist_ok=True)
    with open(f"{SITE}/results/run3/verdicts.json", "w") as f:
        f.write(json.dumps(VERDICTS, indent=1).replace(H, "<the experiment>"))
    if not os.environ.get("HILL_VERDICTS"):  # every check's output in ONE file, by the name of the file the check wrote
        outputs = {os.path.basename(path): load(path) for path in sorted(glob.glob(f"{H}/acc/out/*.json")) if os.path.basename(path) != "verdicts.json"}
        text = json.dumps(outputs, separators=(",", ":")).replace(H, "<the experiment>")
        if len(text) > 2500000:  # without the per-step parts of the training losses, which are most of it
            for value in outputs.values():
                if isinstance(value, dict):
                    value.pop("giou_obj_cls_total", None)
            text = json.dumps(outputs, separators=(",", ":")).replace(H, "<the experiment>")
        with open(f"{SITE}/results/run3/checks.json", "w") as f:
            f.write(text)
with open(f"{SITE}/results/status.json", "w") as f:
    json.dump(status, f, indent=1)
for name, text in FILES.items():
    with open(f"{SITE}/results/{name}", "w") as f:
        f.write(text)
# This update's code: the harness, the rules and prompts of the third climb, and what makes this page.
for name in ("RULES.md", "prompt_tc.txt", "prompt_vm.txt", "bench.py", "measure", "measure.py", "run", "check", "check.py", "setup.sh", "watch.sh"):
    if os.path.exists(f"{H}/{name}"):
        copy(f"{H}/{name}", f"{SITE}/code/run3/{name}")
for side in NAME:
    if os.path.exists(f"{H}/{side}/README.md"):
        copy(f"{H}/{side}/README.md", f"{SITE}/code/run3/README_{side}.md")
for name in ("tools", "base/configs", "acc"):
    if os.path.isdir(f"{H}/{name}"):
        copy_tree(f"{H}/{name}", f"{SITE}/code/run3/{name}", scripts_only=True)
for name in ("base/run_all.sh", "base/run_old.sh", "base/run_trees.sh", "base/run_start.sh", "base/setup_old.sh", "vm/build_rs.sh", "vm/build_pass.sh", "start.sh", "report/make.py", "report/charts.py", "report/earlier.py", "report/shot_fig.js", "report/shot_full.js"):
    if os.path.exists(f"{H}/{name}"):
        copy(f"{H}/{name}", f"{SITE}/code/run3/{name}")
with open(f"{SITE}/index.html", "w") as f:
    f.write(page)

# The charts as images, when the machine has the headless browser the earlier pages used.
for i, name in enumerate(n for n in ("hill_by_tokens", "hill_by_time") if f"{n}.svg" in FILES):
    try:
        subprocess.run(["node", f"{HERE}/shot_fig.js", f"file://{SITE}/index.html", f"{SITE}/results/{name}.png", str(i)], check=True, capture_output=True, timeout=120)
    except Exception as e:
        print(f"make: {name}.png not made ({type(e).__name__})")

# What must not be on a public page: checked over everything this update wrote (the first climb's files were public already).
BANNED = re.compile("|".join(a + b for a, b in (("core-", "v2"), ("are", "as/"), ("int_", "wt"), ("hf_", "[A-Za-z0-9]{8}"), ("coordi", "nator"), ("buil", "der"), (r"\.hf_", "token"))), re.I)
bad = []
for d, _, files in os.walk(SITE):
    for name in files:
        path = os.path.join(d, name)
        rel = os.path.relpath(path, SITE)
        mine = rel == "index.html" or rel.startswith(("code/run3/", "results/today/", "results/run3", "results/earlier/", "results/status.json", "results/hill_"))
        if not mine or name.endswith(".png"):
            continue
        text = open(path, errors="replace").read()
        if rel == "index.html":
            text = re.sub(r"<blockquote class=\"note\">.*?</blockquote>", "", text, flags=re.S)
            if re.search(r"/home/|/tmp/", text):
                bad.append((rel, "a local path"))
        for m in BANNED.finditer(text):
            bad.append((rel, m.group(0)))
# And what is far too much for the code and results of one update: something was copied that is not a script or a result.
count = size = 0
for sub in ("code/run3", "results/run3", "results/today"):
    for d, _, files in os.walk(f"{SITE}/{sub}"):
        count += len(files)
        size += sum(os.path.getsize(os.path.join(d, name)) for name in files)
if count > 1500 or size > 60 << 20:
    bad.append(("code/run3 and results", f"{count} files, {size >> 20} MB"))
for rel, what in sorted(set(bad)):
    print(f"make: NOT FOR PUBLICATION: {rel} contains {what!r}")
print(f"wrote {SITE}/index.html ({len(page):,} bytes); the climb charted: {CLIMB['which']}; third climb: {climb_state()}; "
      f"today's rows: {sorted(base)}; status keys: {sorted(status)}" + (f"; NOT FOR PUBLICATION: {len(set(bad))} findings, see the lines above" if bad else ""))
