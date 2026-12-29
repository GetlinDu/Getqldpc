"""Compare v0.7 and v0.8 on matched shots across BB codes and noise models."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED = "#142D46", "#49627A"
METHODS = ("posterior", "calibrated")
COLORS = ("#586B92", "#007B6B")
NOISE = {"si1000": "SI1000", "uniform": "Uniform", "phenomenological": "Phenomenological",
         "code_capacity": "Code capacity"}


def plot_report(report: dict, path: Path) -> None:
    """Plot block error rates, paired risk differences and warm batch timings."""
    cells = report["cells"]
    if not cells:
        raise ValueError("The calibrated report has no cases")
    top, row, bottom = 1.88, .78, 1.08
    n = len(cells)
    height = top + n * row + bottom
    fig = Figure(figsize=(15.5, height), facecolor="white")

    def text(x, y, value, size=11, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, value, fontsize=size, color=color,
                 va="center", ha=align, weight="bold" if bold else "normal")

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

    shots = sum(c["shots"] for c in cells)
    text(.027, .37, "Logical decoding across codes and noise models", 21, INK, True)
    text(.028, .79, f"{shots:,} paired shots    /    Both decoders use identical inputs within each row.", 12)
    names = ("v0.7.0   Posterior", "v0.8.0   Calibrated")
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(COLORS, names)],
               loc="center right", bbox_to_anchor=(.98, 1 - .54 / height), ncols=2,
               frameon=False, labelcolor=INK, fontsize=12, handlelength=1.25, columnspacing=1.5)
    for left, title, unit, align in (
        (.028, "Circuit", "Code, noise and p", "left"),
        (.253, "Shots", "Paired", "right"),
        (.359, "Block LER", "v0.7 / v0.8", "right"),
        (.397, "Change in block LER", "v0.8 − v0.7 in percentage points", "left"),
        (.672, "Δ LER", "Points", "center"),
        (.735, "Decoding time", "Median µs per shot", "left"),
    ):
        text(left, 1.31, title, 13, INK, True, align)
        text(left, 1.65, unit, align=align)

    effects = [c["effects"]["posterior"] for c in cells]
    forest = panel(.397, .229)
    limit = max(abs(e[k]) for e in effects for k in ("ci95_low", "ci95_high")) * 110 or 1.
    forest.set_xlim(-limit, limit)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    forest.axvline(0, color="#68819B", lw=1.4)
    times = np.array([[c["decoders"][m]["us_per_shot"] for m in METHODS] for c in cells])
    timing = panel(.735, .24)
    timing.set_xlim(0, 1.45 * times.max() or 1.)
    timing.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for j, color in enumerate(COLORS):
        bars = timing.barh(np.arange(n) + (j - .5) * .37, times[:, j], height=.25, color=color)
        timing.bar_label(bars, labels=[f"{t:,.1f}" for t in times[:, j]], padding=4,
                         color=color, fontsize=11, weight="bold" if j else "normal")

    schedules = {c.get("schedule") for c in cells}
    for i, (cell, effect) in enumerate(zip(cells, effects)):
        y = top + (i + .5) * row
        if i % 2 == 0:
            fig.add_artist(Rectangle((.014, 1 - (y + row / 2) / height), .972, row / height,
                                     color="#F1F6FA", lw=0, zorder=-1))
        code = cell["code"].upper().replace("_", "-")
        if len(schedules) > 1 and cell.get("schedule"):
            code += "  ·  " + cell["schedule"]
        noise = cell["noise"]
        text(.028, y - .14, code, 11.5, INK, True)
        text(.028, y + .14, f"{NOISE.get(noise, noise)}   p = {cell['p']:g}")
        text(.253, y, f"{cell['shots']:,}", 11, INK, align="right")
        for j, method in enumerate(METHODS):
            rate = cell["decoders"][method]["failures"] / cell["shots"]
            text(.359, y + (j - .5) * .37 * row, f"{rate:.3%}", 11.5, COLORS[j], j == 1, "right")

        delta = 100 * effect["delta"]
        forest.hlines(i, 100 * effect["ci95_low"], 100 * effect["ci95_high"], color=INK, lw=1.8)
        forest.plot(delta, i, "o", color=INK, ms=7.5, markeredgecolor="white", mew=.9)
        value = f"{delta:+.3f}".replace("-", "−") if delta else "0.000"
        star = "*" if effect["p_holm"] < .05 else ""
        text(.672, y, value + star, 11.5, INK, True, "center")

    text(.028, height - .30, "Negative changes favor v0.8.0. Lines show pointwise paired 95% "
         "confidence intervals.    * Holm-adjusted p < 0.05.")
    fig.savefig(path, dpi=180)
