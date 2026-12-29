"""Matched low-noise decoding results at fixed and distance-scaled round counts."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

INK, MUTED, GRID = "#122D45", "#475F77", "#DCE5EE"
METHODS = ("transfer", "memory")
COLORS = ("#586B92", "#007B6B")


def _rows(report):
    """Combine measured timings with the matched outcomes in each arm."""
    for key, title in (("fixed", "Three rounds"), ("scaled", "Rounds equal to code distance")):
        arm = report["arms"].get(key)
        if not arm:
            continue
        cells = [cell for cell in report["cells"] if cell["arm"] == key]
        codes = sorted(arm["by_code"], key=lambda code: int(code.split("_")[1]))
        rates = "  /  ".join(f"{p:.2%}" for p in sorted({c["p"] for c in cells}))
        rows = []
        for code in codes + [None]:
            stats = arm["pooled"] if code is None else arm["by_code"][code]
            cases = [c for c in cells if code is None or c["code"] == code]
            measurements = [[c["decoders"][m]["us_per_shot"] for m in METHODS] for c in cases]
            weights = [c["shots"] for c in cases]
            if sum(weights) != stats["shots"]:
                raise ValueError("Shot counts disagree between cases and the arm summary")
            times = np.average(measurements, axis=0, weights=weights)
            name = f'{code.upper().replace("_", "-")}  ·  {cases[0]["rounds"]}r' if code else "Pooled"
            rows.append((name, stats, times))
        yield title, rates, rows


def plot_report(report: dict, path: Path) -> None:
    """Plot paired block error changes and shot-weighted timing by code and arm."""
    arms = list(_rows(report))
    if not arms:
        raise ValueError("The memory report has no experiment arms")
    all_rows = [row for _, _, rows in arms for row in rows]
    effects = [s["effects"]["transfer"] for _, s, _ in all_rows]
    err_max = max(abs(e[k]) for e in effects for k in ("ci95_low", "ci95_high")) * 1.12 or .01
    rel = [b / a - 1 for _, _, (a, b) in all_rows]
    time_max = max(.05, max(map(abs, rel)) * 1.1)
    top, gap, heading, row = 1.88, .14, .47, .66
    height = top + len(all_rows) * row + len(arms) * (heading + gap) + 1.02
    fig = Figure(figsize=(15.5, height), facecolor="white")

    def label(x, y, s, size=11, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, s, ha=align, va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal")

    def band(y, h, color):
        fig.add_artist(Rectangle((.014, 1 - (y + h) / height), .972, h / height,
                                 lw=0, color=color, zorder=-1))

    def panel(left, width, n, limit, ticks):
        ax = fig.add_axes([left, 1 - (top + n * row) / height, width, n * row / height])
        ax.set(ylim=(n - .5, -.5), yticks=[], xlim=(-limit, limit))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks, symmetric=True))
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=MUTED, labelbottom=last)
        ax.patch.set_alpha(0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTED, lw=1.1)
        return ax

    label(.026, .37, "Low-noise decoding across syndrome rounds", 21, INK, True)
    shots = sum(c["shots"] for c in report["cells"])
    label(.026, .78, f"SI1000   /   {shots:,} paired shots   /   {len(report['cells'])} circuit and noise settings", 12)
    names = ("v0.9.0   Transfer", "v1.0.0   Memory")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, names)], ncols=2,
               loc="center right", bbox_to_anchor=(.98, 1 - .53 / height),
               frameon=False, labelcolor=INK, fontsize=12, handlelength=1.25)
    for x, title, unit, align in (
        (.026, "Code · rounds", "Paired shots", "left"),
        (.195, "Block LER", "v0.9 / v1.0", "right"),
        (.311, "Rescued / new", "vs v0.9", "right"),
        (.339, "Change in block LER", "Percentage points, paired 95% CI", "left"),
        (.593, "Δ LER", "Points", "center"),
        (.745, "µs per shot", "v0.9 / v1.0", "right"),
        (.772, "Change in decoding time", "Relative to v0.9", "left"),
    ):
        label(x, 1.28, title, 12.5, INK, True, align)
        label(x, 1.6, unit, align=align)

    for j, (title, rates, rows) in enumerate(arms):
        last = j == len(arms) - 1
        band(top, heading, INK)
        label(.026, top + heading / 2, title, 12, "white", True)
        label(.972, top + heading / 2, f"Physical error rates     {rates}", 11.5, "white", align="right")
        top += heading
        forest = panel(.339, .204, len(rows), 100 * err_max, 5)
        timing = panel(.772, .133, len(rows), time_max, 3)
        timing.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
        for i, (name, stats, times) in enumerate(rows):
            y = top + (i + .5) * row
            pooled = i == len(rows) - 1
            if pooled or i % 2:
                band(y - row / 2, row, "#E3EEF6" if pooled else "#F3F7FB")
            label(.026, y - .12, name, 11.6, INK, True)
            label(.026, y + .12, f"{stats['shots']:,}")
            for k, (method, color) in enumerate(zip(METHODS, COLORS)):
                yy = y + (k - .5) * .25
                rate = stats["decoders"][method]["failures"] / stats["shots"]
                label(.195, yy, f"{rate:.3%}", 11.8, color, k == 1, "right")
                label(.745, yy, f"{times[k]:,.1f}", 11.8, color, k == 1, "right")

            e = stats["effects"]["transfer"]
            label(.311, y, f"{e['control_only']:,} / {e['treatment_only']:,}", 11.5, INK, pooled, "right")
            forest.hlines(i, 100 * e["ci95_low"], 100 * e["ci95_high"], color=INK, lw=1.9)
            forest.plot(100 * e["delta"], i, "D" if pooled else "o", color=INK, ms=8, mec="white")
            delta = f"{100 * e['delta']:+.3f}" if e["delta"] else "0.000"
            label(.593, y, delta.replace("-", "−"), 12, INK, True, "center")
            change = times[1] / times[0] - 1
            color = COLORS[1] if change <= 0 else "#B2581C"
            timing.barh(i, change, color=color, height=.43)
            label(.973, y, f"{change:+.1%}".replace("-", "−"), 12, color, True, "right")
        top += len(rows) * row + gap

    label(.026, height - .52, "Negative changes favor v1.0. Rows pool the physical error rates listed for each experiment.")
    label(.026, height - .24, "Intervals are pointwise. Timing is the shot-weighted mean of the per-setting medians.")
    fig.savefig(path, dpi=160)
