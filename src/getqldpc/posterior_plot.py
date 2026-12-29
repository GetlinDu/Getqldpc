"""Compare fast BP corrections, block failures and decoding time across releases."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED = "#142D46", "#49627A"
METHODS = ("accuracy", "guarded", "posterior")
LABELS = ("v0.5.0   Accuracy", "v0.6.0   Guarded", "v0.7.0   Posterior")
COLORS = ("#70859B", "#007E70", "#4844BF")


def plot_report(report: dict, path: Path) -> None:
    """Render the three policies in the same order within every matched case."""
    cells = report["cells"]
    if not cells:
        raise ValueError("The posterior report has no cases")

    n = len(cells)
    top, row, bottom = 2.75, 1.02, 1.18
    height = top + n * row + bottom
    fig = Figure(figsize=(15, height), facecolor="white")

    def text(x, y, value, size=11, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, value, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def band(x, y, width, h, color):
        fig.add_artist(Rectangle((x, 1 - (y + h) / height), width, h / height,
                                 color=color, lw=0, zorder=-1))

    shots = sum(c["shots"] for c in cells)
    text(.028, .36, "Fast BP corrections across three releases", 21, INK, True)
    context = f"{shots:,} paired shots"
    if {"noise", "basis", "rounds"} <= report.keys():
        rounds = report["rounds"]
        context = (f"{report['noise'].upper()}   /   {report['basis']} basis   /   "
                   f"{rounds} round{'s' if rounds != 1 else ''}   /   {context}")
    text(.969, .36, context, 12, MUTED, False, "right")
    band(.016, .76, .968, 1.03, "#EFF4F9")
    text(.030, 1.10, "All cases", 13, INK, True)
    text(.030, 1.46, "Fast BP revisions", 11)
    for j, name in enumerate(METHODS):
        left = .203 + j * .26
        rescued, harmed, changed = (
            sum(c["fast"][name][k] for c in cells) for k in ("rescued", "introduced", "changed")
        )
        share = f"{harmed:,}/{changed:,} harmful ({harmed / changed:.1%})" if changed else "no revisions"
        band(left, 1.005, .014, .18, COLORS[j])
        text(left + .021, 1.10, LABELS[j], 12.5, INK, True)
        text(left, 1.46, f"{rescued:,} rescued   ·   {share}", 10.8, INK)

    for left, title, unit in (
        (.030, "Circuit", "Schedule and noise"),
        (.203, "Rescues", "Wrong → correct"),
        (.392, "Harmful changes", "Correct → wrong"),
        (.581, "Block failures", "Count and rate"),
        (.762, "Decoding time", "µs per shot"),
    ):
        text(left, 2.14, title, 13, INK, True)
        text(left, 2.48, unit)

    # Keep a common horizontal scale for both fast BP counts.
    counts = np.array([[[c["fast"][m][k] for m in METHODS] for c in cells]
                       for k in ("rescued", "introduced")])
    times = np.array([[c["decoders"][m]["us_per_shot"] for m in METHODS] for c in cells])
    for left, width, values, limit, fmt in (
        (.203, .155, counts[0], counts.max(), ",d"),
        (.392, .155, counts[1], counts.max(), ",d"),
        (.762, .205, times, times.max(), ".1f"),
    ):
        ax = fig.add_axes([left, bottom / height, width, n * row / height])
        ax.set_ylim(n - .5, -.5)
        ax.set_xlim(0, 1.34 * limit or 1)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_axisbelow(True)
        ax.patch.set_alpha(0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DAE4EE", lw=.8)
        ax.tick_params(length=0, pad=7, labelsize=10.5, colors=MUTED)
        for j, color in enumerate(COLORS):
            bars = ax.barh(np.arange(n) + (j - 1) * .27, values[:, j], height=.19, color=color)
            ax.bar_label(bars, labels=[format(v, fmt) for v in values[:, j]], color=INK,
                         padding=4, fontsize=10.5, weight="bold" if j == 2 else "normal")

    for i, cell in enumerate(cells):
        if i % 2 == 0:
            band(.016, top + i * row, .968, row, "#F3F7FB")
        center = top + (i + .5) * row
        text(.030, center - .15, cell["label"], 11.5, INK, True)
        text(.030, center + .15, f"p = {cell['p']:g}")
        for j, name in enumerate(METHODS):
            failures = cell["decoders"][name]["failures"]
            y = center + (j - 1) * .27 * row
            text(.626, y, f"{failures:,}", 10.5, INK, j == 2, "right")
            text(.720, y, f"{failures / cell['shots']:.4%}", 10.5, INK, j == 2, "right")

    text(.030, height - .57, "Fast BP means initial convergence before iteration 10. The denominator "
         "counts all fast BP revisions, even when both outputs were wrong.")
    text(.030, height - .25, "Block failures and median batch decoding time cover all exit stages. "
         "Read each group from top to bottom in release order.")
    fig.savefig(path, dpi=180)
