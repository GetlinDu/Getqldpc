"""Render fast BP review outcomes and the paired damping ablation for v0.6.0."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED = "#142D46", "#49627A"
METHODS = ("accuracy", "guarded")
COLORS = ("#70859B", "#007E70")


def plot_report(report: dict, path: Path) -> None:
    """Compare the two review policies and isolate damping within v0.6.0."""
    cells = report["cells"]
    if not cells:
        raise ValueError("The guarded report has no cases")

    n = len(cells)
    top, row, bottom = 1.94, .91, 1.55
    height = top + n * row + bottom
    fig = Figure(figsize=(14.8, height), facecolor="white")
    fig.text(.029, 1 - .44 / height, "Fast BP review and four-cycle damping",
             fontsize=22, weight="bold", color=INK)
    samples = {c["shots"] for c in cells}
    count = (f"{next(iter(samples)):,} paired shots per case" if len(samples) == 1
             else f"{sum(c['shots'] for c in cells):,} paired shots in total")
    fig.text(.030, 1 - .8 / height, f"{count}    /    Fast BP exits before iteration 10",
             fontsize=12, color=MUTED)
    labels = ("v0.5.0   Accuracy", "v0.6.0   Guarded")
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(COLORS, labels)],
               loc="center right", bbox_to_anchor=(.98, 1 - .53 / height), frameon=False,
               ncols=2, fontsize=12, labelcolor=INK, handlelength=1.3, columnspacing=1.6)

    def header(x, title, unit, align="left"):
        fig.text(x, 1 - 1.33 / height, title, ha=align, fontsize=13, color=INK, weight="bold")
        fig.text(x, 1 - 1.68 / height, unit, ha=align, fontsize=11, color=MUTED)

    def panel(left, width):
        ax = fig.add_axes([left, bottom / height, width, n * row / height])
        ax.set_ylim(n - .5, -.5)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.patch.set_alpha(0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DAE4EE", lw=.8)
        ax.tick_params(length=0, pad=7, labelsize=10.5, colors=MUTED)
        return ax

    header(.030, "Circuit", "Schedule and noise")
    header(.207, "Errors introduced", "Correct → wrong")
    header(.377, "Errors corrected", "Wrong → correct")
    header(.590, "Decode time", "µs per shot", "center")
    header(.682, "Damping effect in v0.6.0", "Block LER on − off, percentage points")
    counts = np.array([[[c["fast"][m][k] for m in METHODS] for c in cells]
                       for k in ("introduced", "rescued")])
    for left, values in zip((.207, .377), counts):
        ax = panel(left, .14)
        ax.set_xlim(0, max(1, counts.max() * 1.32))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        for j, color in enumerate(COLORS):
            bars = ax.barh(np.arange(n) + (j - .5) * .32, values[:, j], height=.24, color=color)
            ax.bar_label(bars, padding=4, color=INK, fontsize=11, weight="bold" if j else "normal")

    forest = panel(.682, .207)
    effects = [c["effects"]["no_pulse"] for c in cells]
    limit = max(abs(e[k]) for e in effects for k in ("ci95_low", "ci95_high")) * 110 or 1
    forest.set_xlim(-limit, limit)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    forest.axvline(0, color="#6A819A", lw=1.3)
    for i, (cell, effect) in enumerate(zip(cells, effects)):
        y = 1 - (top + (i + .5) * row) / height
        if i % 2 == 0:
            fig.add_artist(Rectangle((.016, y - row / height / 2), .968, row / height,
                                     color="#F1F6FA", lw=0, zorder=-1))
        fig.text(.030, y + .05 / height, cell["label"], color=INK, fontsize=11.5, weight="bold")
        fig.text(.030, y - .22 / height, f"p = {cell['p']:g}", color=MUTED, fontsize=11)
        for j, name in enumerate(METHODS):
            time = cell["decoders"][name]["us_per_shot"]
            fig.text(.590, y - (j - .5) * .32 * row / height, f"{time:.1f}", ha="center",
                     va="center", color=COLORS[j], fontsize=11.5, weight="bold")
        delta = 100 * effect["delta"]
        color = "#4844BF"
        forest.hlines(i, 100 * effect["ci95_low"], 100 * effect["ci95_high"], color=color, lw=2)
        forest.plot(delta, i, "o", color=color, ms=8, mec="white", mew=.8)
        estimate = f"{delta:+.3f}".replace("-", "−") if delta else "0.000"
        star = "*" if effect["p_holm"] < .05 else ""
        fig.text(.941, y, estimate + star, color=color, ha="center", va="center",
                 fontsize=11.5, weight="bold")

    rates = []
    for j, name in enumerate(METHODS):
        changed = sum(c["fast"][name]["changed"] for c in cells)
        harmed = counts[0, :, j].sum()
        rates.append(f"{harmed:,} / {changed:,} ({harmed / changed:.1%})" if changed else "no changes")
    fig.text(.03, .85 / height, "Harmful changes among all fast BP revisions    /    "
             f"v0.5.0   {rates[0]}       v0.6.0   {rates[1]}", fontsize=11.5, color=INK, weight="bold")
    fig.text(.03, .52 / height, "Totals include revisions where both predictions were wrong. "
             "Decode time and the damping comparison cover all shots.", fontsize=11, color=MUTED)
    fig.text(.03, .21 / height, "Negative values favor damping. Lines show pointwise paired 95% "
             "confidence intervals.    * Holm-adjusted p < 0.05.", fontsize=11, color=MUTED)
    fig.savefig(path, dpi=180)
