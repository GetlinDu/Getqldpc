"""Plot the three-release Relay-LSD comparison from a recorded accuracy report."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED = "#142D46", "#49627A"
METHODS = ("off", "adaptive", "accuracy")
COLORS = ("#70859B", "#007E70", "#4844BF")


def plot_report(report: dict, path: Path) -> None:
    """Show matched block error rates, decode times and paired v0.5.0 differences."""
    cells = report["cells"]
    if not cells:
        raise ValueError("The accuracy report has no cases")

    n = len(cells)
    top, row, bottom = 1.95, 1.03, 1.28
    height = top + row * n + bottom
    fig = Figure(figsize=(14.5, height), facecolor="white")
    fig.text(.029, 1 - .44 / height, "Relay-LSD across three releases",
             fontsize=22, weight="bold", color=INK)
    shots = {c["shots"] for c in cells}
    sampling = (f"{next(iter(shots)):,} paired shots per case" if len(shots) == 1
                else f"{sum(c['shots'] for c in cells):,} paired shots in total")
    if {"noise", "basis", "rounds"} <= report.keys():
        rounds = report["rounds"]
        sampling = (f"{report['noise'].upper()}    /    {report['basis']} basis    /    "
                    f"{rounds} round{'s' if rounds != 1 else ''}    /    {sampling}")
    fig.text(.030, 1 - .80 / height, sampling, fontsize=12, color=MUTED)
    labels = ("v0.3.0   β = 0", "v0.4.0   Adaptive", "v0.5.0   Accuracy")
    fig.legend(handles=[Patch(color=c, label=name) for c, name in zip(COLORS, labels)],
               loc="center right", bbox_to_anchor=(.98, 1 - .51 / height), frameon=False,
               ncols=3, fontsize=12, labelcolor=INK, handlelength=1.3, columnspacing=1.5)

    def header(left, title, unit):
        fig.text(left, 1 - 1.33 / height, title, fontsize=13, weight="bold", color=INK)
        fig.text(left, 1 - 1.68 / height, unit, fontsize=11, color=MUTED)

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
    header(.207, "Block logical error rate", "Percent")
    header(.447, "Decoding time", "µs per shot")
    header(.686, "Change in block error rate", "v0.5.0 − reference, percentage points")
    for left, key, scale, fmt in ((.207, "ler", 100, ".2f"), (.447, "us_per_shot", 1, ".1f")):
        ax = panel(left, .208)
        values = np.array([[c["decoders"][m][key] for m in METHODS] for c in cells]) * scale
        ax.set_xlim(0, 1.35 * values.max() or 1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for j, color in enumerate(COLORS):
            bars = ax.barh(np.arange(n) + (j - 1) * .265, values[:, j], height=.19, color=color)
            ax.bar_label(bars, labels=[format(v, fmt) for v in values[:, j]], color=INK,
                         padding=4, fontsize=10.5, weight="bold" if j == 2 else "normal")

    forest = panel(.686, .206)
    bounds = [c["effects"][m][k] for c in cells for m in METHODS[:2]
              for k in ("ci95_low", "ci95_high")]
    limit = max(map(abs, bounds)) * 110 or 1
    forest.set_xlim(-limit, limit)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    forest.axvline(0, color="#6A819A", lw=1.2)
    for i, cell in enumerate(cells):
        y = 1 - (top + (i + .5) * row) / height
        if i % 2 == 0:
            fig.add_artist(Rectangle((.016, y - row / height / 2), .968, row / height,
                                     color="#F1F6FA", lw=0, zorder=-1))
        fig.text(.030, y + .05 / height, cell["label"], color=INK, fontsize=11.5, weight="bold")
        fig.text(.030, y - .22 / height, f"p = {cell['p']:g}", fontsize=11, color=MUTED)
        for j, reference in enumerate(METHODS[:2]):
            effect = cell["effects"][reference]
            level = i + (j - .5) * .36
            delta = 100 * effect["delta"]
            forest.hlines(level, 100 * effect["ci95_low"], 100 * effect["ci95_high"],
                          color=COLORS[j], lw=2)
            forest.plot(delta, level, "o", color=COLORS[j], ms=7.5, mec="white", mew=.8)
            star = "*" if effect["p_holm"] < .05 else ""
            estimate = (f"{delta:+.3f}".replace("-", "−") if delta else "0.000") + star
            forest.text(1.25, level, estimate, transform=forest.get_yaxis_transform(),
                        ha="center", va="center", fontsize=11, weight="bold", color=COLORS[j])

    fig.text(.030, .53 / height, "Intervals compare v0.5.0 with v0.3.0 (upper) and v0.4.0 "
             "(lower). Negative values favor v0.5.0.", fontsize=11, color=MUTED)
    fig.text(.030, .22 / height, "Lines show pointwise 95% paired confidence intervals.    "
             "* Holm-adjusted p < 0.05.", fontsize=11, color=MUTED)
    fig.savefig(path, dpi=180)
