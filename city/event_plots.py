"""Draw the MatrixCity event benchmark using only the measured physics timings.

Run `python event_plots.py results/events` to create scaling.png.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter


WORLD, K, TICKS, HZ = 1024, 128, 7200, 120
INK, MUTED, GRID = "#162d43", "#425d73", "#dbe4eb"
BLUE, ORANGE, GREEN = "#265b9f", "#b44d0f", "#007666"
STYLES = {
    "full": ("Indexed full", BLUE, "o", "-"),
    "regional": ("Regional PPT", ORANGE, "s", "--"),
    "event": ("Event PPT", GREEN, "^", "-"),
}


def read(path):
    by_case = defaultdict(dict)
    sites = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            n, k, t, particles = (int(row[x]) for x in ("districts", "k", "ticks", "particles"))
            if sites.setdefault(n, particles) != particles or n * k != int(row["balls"]):
                raise ValueError(f"Inconsistent population in {row}")
            key = n, k, t, row["solver"]
            repeat = int(row["repeat"])
            seconds = float(row["physics_s"])
            if not 0 < seconds < float("inf") or repeat in by_case[key]:
                raise ValueError(f"Invalid time or duplicate trial in {row}")
            by_case[key][repeat] = seconds * 1000
    return by_case, sites


def site_label(x):
    return f"{x / 1e6:.3g}M" if x >= 1e6 else f"{x / 1e3:.3g}k"


def heading(ax, letter, title, note):
    kw = dict(transform=ax.transAxes, va="bottom", clip_on=False)
    ax.text(0, 1.16, letter, color=GREEN, weight="bold", fontsize=14, **kw)
    ax.text(.059, 1.16, title, color=INK, weight="bold", fontsize=14, **kw)
    ax.text(0, 1.045, note, color=MUTED, fontsize=10.4, **kw)


def series(ax, x, rows, solver, denominator=None):
    y = [median(r) for r in rows]
    if denominator is None:
        errors = [[m - min(r) for m, r in zip(y, rows)], [max(r) - m for m, r in zip(y, rows)]]
    else:
        y = [m / median(d) for m, d in zip(y, denominator)]
        errors = None
    _, color, marker, line = STYLES[solver]
    return ax.errorbar(x, y, errors, color=color, lw=2, linestyle=line, marker=marker,
                       markerfacecolor=color if solver == "event" else "white",
                       markeredgewidth=1.6, ms=7 if solver == "full" else 6,
                       capsize=3.3, elinewidth=1.3, clip_on=False)[0]


def axes_style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, labelpad=7)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color=GRID, lw=.95)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9aafbf")
    ax.tick_params(length=0, pad=6, colors=MUTED)


def controls(ax, ks, timings):
    """Display milliseconds with a common bar scale, preserving small differences in print."""
    rows = [("full", "Indexed full", BLUE), ("analytic", "Full + analytic launch", BLUE),
            ("regional", "Regional PPT", ORANGE), ("pruned", "Regional − remote grains", ORANGE)]
    if any((WORLD, k, TICKS, "frozen") in timings for k in ks):
        rows.append(("frozen", "Event, fixed active set", GREEN))
    rows.append(("event", "Event PPT", GREEN))
    values = [[median(timings[WORLD, k, TICKS, solver].values()) for k in ks]
              for solver, _, _ in rows]
    largest = max(map(max, values))
    ax.set_axis_off()
    top = len(rows)
    ax.set(xlim=(-2.55, len(ks)), ylim=(-.55, top + .62))
    ax.text(-2.55, top, "Balls per district", weight="bold", color=INK, va="center")
    for j, k in enumerate(ks):
        ax.text(j + .48, top, str(k), weight="bold", color=INK, ha="center", va="center")
    ax.axhline(top - .5, color=INK, lw=.9)
    for i, ((_, label, color), times) in enumerate(zip(rows, values)):
        y = top - 1 - i
        ax.axhline(y - .5, color=GRID, lw=.85)
        ax.text(-2.55, y, label, color=color, va="center", fontsize=10.2)
        for j, ms in enumerate(times):
            ax.barh(y, .88 * ms / largest, left=j + .04, height=.72, color=color, alpha=.14)
            ax.text(j + .48, y, f"{ms:,.0f}", color=INK, va="center", ha="center",
                    weight="bold" if y == 0 else "normal")


def plot(root):
    runs, sites = read(root / "measurements.csv")
    sizes = sorted(n for n, k, t, s in runs if (k, t, s) == (K, TICKS, "full"))
    ticks = sorted(t for n, k, t, s in runs if (n, k, s) == (WORLD, K, "full"))
    ks = sorted(k for n, k, t, s in runs if (n, t, s) == (WORLD, TICKS, "full"))
    x = [sites[n] for n in sizes]
    seconds = [t / HZ for t in ticks]
    by_size = {s: [runs[n, K, TICKS, s].values() for n in sizes] for s in STYLES}
    by_time = {s: [runs[WORLD, K, t, s].values() for t in ticks] for s in STYLES}
    fig = Figure(figsize=(13.8, 9.4), facecolor="white")
    (a, b), (c, d) = fig.subplots(2, 2)
    fig.subplots_adjust(top=.765, bottom=.143, left=.083, right=.964, hspace=.72, wspace=.245)
    fig.text(.05, .934, "MatrixCity   /   Offscreen collision chains",
             fontsize=22, color=INK, weight="bold")
    fig.text(.05, .891, "Batched GPU physics    •    One observed district    •    120 ticks per simulated second    •    "
             "Cumulative wall time, excluding setup and rendering", color=MUTED, fontsize=11.4)
    heading(a, "A", "Larger worlds", "60 simulated seconds   ·   128 balls per district")
    heading(b, "B", "Longer runs", f"{sites[WORLD]:,} city particles   ·   {K*WORLD:,} balls")
    heading(c, "C", "Speedup of event PPT", "Baseline time divided by event time in panel A")
    heading(d, "D", "Controls and chain length", "1,024 districts   ·   60 simulated seconds   ·   Wall time in ms")

    handles = []
    for s in STYLES:
        handles.append(series(a, x, by_size[s], s))
        series(b, seconds, by_time[s], s)
        if s != "event":
            series(c, x, by_size[s], s, by_size["event"])
    fig.legend(handles, [v[0] for v in STYLES.values()], ncol=3, frameon=False, loc="upper right",
               bbox_to_anchor=(.973, .974), fontsize=11, handlelength=2.25, columnspacing=1.3)
    for ax in a, c:
        ax.set_xscale("log")
        ax.set_xticks(x, [site_label(p) for p in x])
        ax.xaxis.set_minor_locator(NullLocator())
        axes_style(ax, "MatrixCity particles   (log scale)", "Wall time (ms)" if ax is a else "Speedup")
    b.set_xticks(seconds, [f"{s:.3g}" for s in seconds])
    axes_style(b, "Simulated time (s)", "Wall time (ms)")
    c.axhline(1, color=MUTED, ls=":", lw=1.3, zorder=1)
    c.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    c.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    controls(d, ks, runs)
    fig.add_artist(Line2D([.05, .965], [.06, .06], transform=fig.transFigure, color=GRID))
    fig.text(.05, .026, "Times are medians. Whiskers span all trials. Speedups compare medians. Above 1×, event PPT is faster. "
             "Table bars share a common scale.", fontsize=10.2, color=MUTED)
    fig.savefig(root / "scaling.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    with mpl.rc_context({"font.size": 10.5, "font.family": "DejaVu Sans",
                         "axes.labelcolor": INK, "text.color": INK}):
        plot(parser.parse_args().root)


if __name__ == "__main__":
    main()
