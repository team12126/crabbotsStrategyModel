"""Charts and tables for results.md.

Run from the repository root (the PC's .venv has matplotlib):

    python docs/results/make_results.py

It reads docs/results/milestones.json, writes the PNG charts next to it, and refreshes the generated
blocks of results.md (the text between <!-- name:start --> and <!-- name:end -->). The text outside
those blocks is written by hand.

With --dark the same charts are drawn on black, ours in orange, into docs/results/dark/ (results.md is left alone):

    python docs/results/make_results.py --dark

To record a new milestone: add an entry to "timeline" in milestones.json, update the series the
new result belongs to, run this script, and edit the headline table in results.md.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = json.loads((HERE / "milestones.json").read_text(encoding="utf-8"))

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
OURS = "#257de0"      # this project
BEFORE = "#b4b4b4"    # the same thing before the change
COMP = "#f47230"      # the competitor's published figure
AQUA = "#00b894"      # a second measure of ours (share named)
DARK = "--dark" in sys.argv
OUT = HERE
NAME = "blue"         # the colour word the chart notes use for ours
if DARK:              # black background, ours in orange; colours checked for contrast and colour-blind separation on black
    INK, MUTED, GRID, SURFACE = "#f2f2f2", "#a0a0a0", "#262626", "#000000"
    OURS, BEFORE, COMP, AQUA = "#e8702e", "#7a7a7a", "#3b8eea", "#22b48f"
    NAME = "orange"
    OUT = HERE / "dark"
    OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)


def header(fig, title, sub=None):
    h = fig.get_figheight()
    fig.text(0.0, 1 + (0.42 if sub else 0.12) / h, title, fontsize=13, fontweight="bold", ha="left", va="bottom")
    if sub:
        fig.text(0.0, 1 + 0.10 / h, sub, fontsize=9, color=MUTED, ha="left", va="bottom")


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fmt(v, digits=1):
    return f"{v:.{digits}f}%"


def bars(ax, labels, values, colors, digits=1, ylim=None, suffix="%"):
    xs = range(len(values))
    ax.bar(xs, values, color=colors, width=0.62)
    for x, v in zip(xs, values):
        ax.text(x, v + (ylim[1] - ylim[0]) * 0.015 if ylim else v, f"{v:.{digits}f}{suffix}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)
    if ylim:
        ax.set_ylim(*ylim)
    style(ax)


def line_panel(ax, steps, values, title, color, digits=1, ylim=None, lower_is_better=False):
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o",
            markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    for i, v in pts:
        ax.annotate(f"{v:.{digits}f}", (i, v), xytext=(0, 7), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK, zorder=4)
    ax.set_title(title + ("  (lower is better)" if lower_is_better else ""), fontsize=10, loc="left", color=INK)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, fontsize=7.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, len(steps) - 0.5)
    style(ax)


# --------------------------------------------------------------------------------------------- charts

def chart_detector():
    items = DATA["detector_found"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars(ax, [i["label"] for i in items], [i["value"] for i in items], [OURS] * len(items), 0, (0, 105))
    ax.set_ylabel("robots found (%)")
    header(fig, "Detector: robots found on the reviewed test frames",
           "103 held-out frames, 479 robots boxed by two reviewers; conf = detector confidence cut-off")
    save(fig, "detector.png")


def chart_reader():
    rows = DATA["reader"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    labels = [r["version"] for r in rows]
    bars(axes[0], labels, [r["top1"] for r in rows], [OURS] * len(rows), 1, (0, 110))
    axes[0].set_title("Number read right (held-back crops)", fontsize=10, loc="left")
    bars(axes[1], labels, [r["usable"] for r in rows], [OURS] * len(rows), 0, (0, 100))
    axes[1].set_title("Crops read with confidence, none wrong", fontsize=10, loc="left")
    fig.tight_layout(w_pad=3)
    header(fig, "Bumper reader versions", "validation matches with teams the reader never trained on")
    save(fig, "reader.png")


def chart_setup():
    s = DATA["setup"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    vals = [x["ok"] for x in s["steps"]]
    bars(ax, [x["label"] for x in s["steps"]], vals, [OURS] * len(vals), 0, (0, s["of"] + 3), suffix=f" of {s['of']}")
    ax.axhline(s["of"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(vals) - 0.5, s["of"] + 0.3, "all 24", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_ylabel("events set up right")
    header(fig, "Automatic camera set-up on events it has never seen",
           "24 random 2026 events, judged by the drawn field lines")
    save(fig, "camera_setup.png")


def chart_calibration():
    c = DATA["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, key, title in ((axes[0], "median_cm", "Median error"), (axes[1], "p90_cm", "90th percentile")):
        bars(ax, ["before refit", "after refit"], [c["before"][key], c["after"][key]], [BEFORE, OURS], 1, (0, c["before"][key] * 1.2), suffix=" cm")
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout(w_pad=3)
    header(fig, "Field-position error of the camera fit", "leave-one-out on 549 tag groups from 51 events; lower is better")
    save(fig, "calibration.png")


def chart_hand_main():
    h = DATA["hand_main_view"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.1))
    line_panel(axes[0], h["steps"], h["followed"], "Robots followed (%)", OURS, 1, (65, 100))
    line_panel(axes[1], h["steps"], h["right"], "Right team shown (%)", OURS, 1, (45, 95))
    line_panel(axes[2], h["steps"], h["wrong"], "Wrong team shown (%)", OURS, 1, (0, 21), lower_is_better=True)
    fig.tight_layout(w_pad=2)
    header(fig, "Four hand-tracked matches, main camera view, 9 to 10 December",
           "each point is the value reported when that change was made (names after the last two steps were re-solved from saved reads)")
    save(fig, "hand_tracked_dec9.png")


def chart_hand_visible():
    h = DATA["hand_visible"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    line_panel(axes[0], h["steps"], h["followed"], "Visible robots followed (%)", OURS, 1, (86, 98))
    line_panel(axes[1], h["steps"], h["right"], "Right team shown (%)", OURS, 1, (78, 98))
    line_panel(axes[2], h["steps"], h["wrong"], "Wrong team shown (%)", OURS, 2, (0, 1.3), lower_is_better=True)
    fig.tight_layout(w_pad=2)
    header(fig, "Four hand-tracked matches, every visible robot, 10 to 11 December",
           "scored every 0.25 s within 1 m; a gap in a line means that step was not measured on its own")
    save(fig, "hand_tracked_dec10.png")


def pair_panels(name, title, sub, before, after, specs, w=3.2):
    fig, axes = plt.subplots(1, len(specs), figsize=(w * len(specs), 3.4))
    for ax, (key, label, digits, top, suffix) in zip(axes, specs):
        bars(ax, ["before", "after"], [before[key], after[key]], [BEFORE, OURS], digits, (0, top), suffix=suffix)
        ax.set_title(label, fontsize=10, loc="left")
    fig.tight_layout(w_pad=2.5)
    header(fig, title, sub)
    save(fig, name)


def chart_nine():
    n = DATA["nine_matches"]
    pair_panels("nine_matches.png", "New detector (vH2): nine labelled matches from events it never trained on",
                "whole tracker run; box-labelled robots", n["before"], n["after"],
                [("nothing", "Visible robot with nothing on it\n(lower is better)", 1, 7, "%"),
                 ("right", "Right team shown\n(higher is better)", 1, 110, "%"),
                 ("wrong", "Wrong team shown\n(lower is better)", 2, 1.4, "%")], 3.6)


def chart_blind_four():
    b = DATA["blind_four"]
    pair_panels("blind_four.png", "Camera-view fix: four never-seen matches, hand-labelled",
                "Mexico, Virginia, Las Vegas, Hartford; pooled; the view fix is the only change",
                b["before"], b["after"],
                [("nothing", "Nothing on a visible robot\n(lower is better)", 2, 13, "%"),
                 ("right", "Right team shown\n(higher is better)", 1, 110, "%"),
                 ("wrong", "Wrong team shown\n(lower is better)", 2, 0.7, "%"),
                 ("jumps", "Marker jumps to another robot\n(lower is better)", 0, 23, "")], 3.6)


def chart_benchmark():
    rows = sorted(DATA["benchmark"], key=lambda r: r["latest"][0])
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * n + 1.6), sharey=True)
    ys = list(range(n))
    for ax, idx, title in ((axes[0], 0, "Robot-time placed (%)"), (axes[1], 1, "Share of that time with a team number (%)")):
        for y, r in zip(ys, rows):
            first, latest = r["first"][idx], r["latest"][idx]
            if abs(first - latest) > 0.05:
                ax.plot([first, latest], [y, y], color=BEFORE, linewidth=2.5, zorder=2)
                ax.scatter([first], [y], s=30, color=BEFORE, zorder=3)
            hollow = bool(r.get("pending"))
            ax.scatter([latest], [y], s=62, facecolor=SURFACE if hollow else OURS, edgecolor=OURS, linewidth=2, zorder=4)
            ax.text(max(first, latest) + 1.3, y, f"{latest:.1f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(50, 106)
        ax.set_title(title, fontsize=10, loc="left")
        style(ax, "x")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r["match"] for r in rows], fontsize=8.5)
    fig.tight_layout(w_pad=2)
    header(fig, "Never-seen matches without hand labels: newest run per match",
           f"grey dot = first run, {NAME} dot = newest run (a hollow dot would mean a rerun is still going); axes start at 50%")
    save(fig, "benchmark.png")


def chart_never_seen():
    """The average and the median of the benchmark matches (never seen, no hand labels), newest run of each."""
    import statistics

    rows = DATA["benchmark"]
    placed = [r["latest"][0] for r in rows]
    named = [r["latest"][1] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    width, gap = 0.34, 0.04
    for i, values in enumerate((placed, named)):
        for j, (stat, v) in enumerate((("Average", statistics.mean(values)), ("Median", statistics.median(values)))):
            x = i + (j - 0.5) * (width + gap)
            ax.bar(x, v, width=width, facecolor=OURS if j == 0 else SURFACE, edgecolor=OURS, linewidth=2,
                   label=stat if i == 0 else None)
            ax.text(x, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Robot-time placed\n(a robot shown at a position)", "Share of that time\nwith a team number"], fontsize=10)
    ax.set_ylim(0, 124)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    style(ax)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), labelcolor=INK, fontsize=9.5)
    header(fig, f"{len(rows)} matches it had never seen",
           "2026 events, no hand labels, newest run of each match; average and median over the matches")
    save(fig, "never_seen.png")


def chart_auton():
    a = DATA["autonomous"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    bars(axes[0], ["followed\nwithin 1 m"], [a["followed"]], [OURS], 1, (0, 105))
    axes[0].set_title("Autonomous period, robots followed", fontsize=10, loc="left")
    bars(axes[1], ["median", "90th\npercentile"], [a["median_m"], a["p90_m"]], [OURS, OURS], 2, (0, 0.75), suffix=" m")
    axes[1].set_title("Position error", fontsize=10, loc="left")
    bars(axes[2], ["detected", "filled in"], [a["over_1m_detected"], a["over_1m_filled"]], [OURS, BEFORE], 1, (0, 32))
    axes[2].set_title("Positions more than 1 m off", fontsize=10, loc="left")
    fig.tight_layout(w_pad=2.5)
    header(fig, "Autonomous path accuracy", "four hand-tracked matches; the 15 s (2025) or 20 s (2026) autonomous period")
    save(fig, "autonomous.png")


def chart_versus():
    v = DATA["versus"]
    colors = [COMP, OURS, OURS]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, key, title, digits, top in ((axes[0], "followed", "Robots followed (higher is better)", 1, 112),
                                        (axes[1], "right", "Right team shown (higher is better)", 1, 112),
                                        (axes[2], "wrong", "Wrong team shown (lower is better)", 2, 1.4)):
        bars(ax, v["labels"], v[key], colors, digits, (0, top))
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout(w_pad=2)
    header(fig, "Against the competitor's published figures",
           "ours: one camera, our scoring of their rules; theirs: three cameras, their own scoring. Treat as rough.")
    save(fig, "versus_competitor.png")


def curve_stats():
    """Per number of hand-marked events: (n found, n within 0.5 m, n within 0.35 m, median of found, errors)."""
    g = DATA["new_game"]
    out = {}
    for n, d in g["error_m"].items():
        vals = [v for v in d.values() if v is not None]
        s = sorted(vals)
        mid = len(s) // 2
        median = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2
        out[int(n)] = (len(vals), sum(v <= 0.5 for v in vals), sum(v <= 0.35 for v in vals), median, d)
    return out


def chart_new_game():
    stats = curve_stats()
    ns = sorted(stats)
    top = 3.6
    events = DATA["new_game"]["events"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    slot = 0.052   # every event keeps its own place inside a group, so one event can be followed from group to group
    for i, n in enumerate(ns):
        found, within, _, median, d = stats[n]
        for k, ev in enumerate(events):
            x = i + (k - (len(events) - 1) / 2) * slot
            v = d.get(ev)
            if v is None:
                ax.scatter([x], [top - 0.15], marker="x", s=46, color=INK, linewidth=1.6, zorder=4)
                ax.text(x, top - 0.33, ev, fontsize=7, color=MUTED, ha="center", va="top")
            else:
                ax.scatter([x], [v], s=40, color=OURS, edgecolor=SURFACE, linewidth=1, zorder=3)
                if v > 1.0:
                    ax.text(x + 0.03, v, ev, fontsize=7, color=MUTED, ha="left", va="center")
        ax.plot([i - 0.33, i + 0.33], [median, median], color=INK, linewidth=2, zorder=5)
        ax.text(i + 0.36, median, f"{median:.2f} m", va="center", fontsize=8.5, color=INK)
    ax.axhline(0.5, color=COMP, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(len(ns) - 0.45, 0.53, "0.5 m", color=COMP, fontsize=8.5, ha="right", va="bottom")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"{n} hand-marked event" + ("s" if n > 1 else "") +
                        f"\nfound {stats[n][0]} of {len(events)}\nwithin 0.5 m: {stats[n][1]} of {len(events)}" for n in ns],
                       fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_ylabel("Field position error of the camera set-up (m)", fontsize=9)
    style(ax)
    header(fig, "Teaching the camera model a new game: 10 unseen events, one match each",
           "2025 treated as a new game; dot = one event (same place in every group), line = median, x = camera not found")
    save(fig, "new_game.png")


# --------------------------------------------------------------------------------------------- tables

def cell(text):
    return str(text).replace("|", "/").replace("\n", " ")


def timeline_md():
    lines = ["| Date | Milestone | Result | Where it comes from |", "|---|---|---|---|"]
    for e in DATA["timeline"]:
        lines.append(f"| {e['date']} | {cell(e['milestone'])} | {cell(e['result'])} | {cell(e['evidence'])} |")
    return "\n".join(lines)


def benchmark_md():
    lines = [DATA["benchmark_note"], "",
             "| Match | Placed, first run | Placed, newest | Named, first run | Named, newest | Newest run |",
             "|---|---|---|---|---|---|"]
    rows = sorted(DATA["benchmark"], key=lambda r: r["match"])
    for r in rows:
        stage = r["stage"] + (" (rerun running)" if r.get("pending") else "")
        lines.append(f"| {r['match']} | {r['first'][0]:.1f}% | {r['latest'][0]:.1f}% | {r['first'][1]:.1f}% | {r['latest'][1]:.1f}% | {stage} |")
    placed = [r["latest"][0] for r in rows]
    named = [r["latest"][1] for r in rows]
    lines.append(f"| **mean of {len(rows)}** | {sum(r['first'][0] for r in rows) / len(rows):.1f}% | **{sum(placed) / len(rows):.1f}%** "
                 f"| {sum(r['first'][1] for r in rows) / len(rows):.1f}% | **{sum(named) / len(rows):.1f}%** | |")
    for f in DATA.get("benchmark_failed", []):
        lines.append("")
        lines.append(f"Not in the table: {f}.")
    return "\n".join(lines)


def hand_now_md():
    h = DATA["hand_now"]
    lines = [f"Scored {h['scored']}.", "",
             "| Match | Visible robots followed | Right team | Wrong team |", "|---|---|---|---|"]
    for m in h["matches"]:
        lines.append(f"| {m['match']} | {m['followed']:.1f}% | {m['right']:.1f}% | {m['wrong']:.2f}% |")
    lines.append(f"| **mean of the four** | **{h['mean']['followed']:.1f}%** | **{h['mean']['right']:.1f}%** | **{h['mean']['wrong']:.2f}%** |")
    lines.append(f"| pooled over all samples | {h['pooled']['followed']:.1f}% | {h['pooled']['right']:.1f}% | {h['pooled']['wrong']:.2f}% |")
    return "\n".join(lines)


def new_game_md():
    g = DATA["new_game"]
    stats = curve_stats()
    ev = g["events"]
    lines = [g["note"], "",
             "| Hand-marked 2025 events | Camera found | Within 0.5 m | Within 0.35 m | Median error | Worst event |",
             "|---|---|---|---|---|---|"]
    for n in sorted(stats):
        found, within, tight, median, d = stats[n]
        worst = max((v, k) for k, v in d.items() if v is not None)
        lines.append(f"| {n} | {found} of {len(ev)} | {within} | {tight} | {median:.2f} m | {worst[1]} ({worst[0]:.1f} m) |")
    return "\n".join(lines)


def bench25_md():
    b = DATA["bench25"]
    new = any(r.get("new") for r in b["rows"])
    head = "| Match | Placed | Named | Robots placed at all | Placed, robots on the field |"
    sep = "|---|---|---|---|---|"
    if new:
        head += " With the new camera model: placed | named | placed, robots on the field |"
        sep += "---|---|---|"
    lines = [b["note"], "", head, sep]
    for r in b["rows"]:
        o = r["old"]
        row = f"| {r['match']} | {o['placed']:.1f}% | {o['named']:.1f}% | {o['robots']} of 6 | {o['on_field']:.1f}% |"
        if new:
            n = r.get("new")
            row += f" {n['placed']:.1f}% | {n['named']:.1f}% | {n['on_field']:.1f}% |" if n else " | | |"
        lines.append(row)
    rows = b["rows"]

    def mean(key, which="old"):
        v = [r[which][key] for r in rows if r.get(which)]
        return sum(v) / len(v) if v else None
    def up(v):                      # a mean that ends in exactly .x5 rounds up, as people read it
        return f"{math.floor(v * 10 + 0.5 + 1e-9) / 10:.1f}%"
    row = f"| **mean of {len(rows)}** | **{up(mean('placed'))}** | **{up(mean('named'))}** | | **{up(mean('on_field'))}** |"
    if new:
        row += f" **{up(mean('placed', 'new'))}** | **{up(mean('named', 'new'))}** | **{up(mean('on_field', 'new'))}** |"
    lines.append(row)
    return "\n".join(lines)


def adapt24_md():
    a = DATA["adapt24"]
    lines = [a["note"], "", "| Match | Lens | Clock read | Score counter (red-blue) | Official | Counter in range | Camera set up |",
             "|---|---|---|---|---|---|---|"]
    for r in a["rows"]:
        lines.append(f"| {r['match']} | {r['lens']} | {r['clock'][0]:.0f}-{r['clock'][1]:.0f} s | {r['stream'][0]}-{r['stream'][1]} | "
                     f"{r['official'][0]}-{r['official'][1]} | {'yes' if r['fits'] else 'no'} | {'yes' if r['camera'] else 'no'} |")
    rows = a["rows"]
    for lens in ("heavy fisheye", "normal wide"):
        sub = [r for r in rows if r["lens"] == lens]
        lines.append(f"| **{lens}** | | {len(sub)} of {len(sub)} | | | {sum(r['fits'] for r in sub)} of {len(sub)} | {sum(r['camera'] for r in sub)} of {len(sub)} |")
    return "\n".join(lines)


def replace_block(text, name, body):
    a, b = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    i, j = text.index(a) + len(a), text.index(b)
    return text[:i] + "\n" + body.strip() + "\n" + text[j:]


def main():
    for fn in (chart_detector, chart_reader, chart_setup, chart_calibration, chart_hand_main, chart_hand_visible,
               chart_nine, chart_blind_four, chart_benchmark, chart_never_seen, chart_auton, chart_versus, chart_new_game):
        fn()
        print("chart", fn.__name__)
    if DARK:
        return
    path = ROOT / "results.md"
    text = path.read_text(encoding="utf-8")
    text = replace_block(text, "timeline", timeline_md())
    text = replace_block(text, "benchmark", benchmark_md())
    text = replace_block(text, "handnow", hand_now_md())
    text = replace_block(text, "newgame", new_game_md())
    text = replace_block(text, "bench25", bench25_md())
    text = replace_block(text, "adapt24", adapt24_md())
    text = replace_block(text, "updated", f"Last updated {DATA['updated']}.")
    path.write_text(text, encoding="utf-8")
    print("results.md refreshed")


if __name__ == "__main__":
    main()
