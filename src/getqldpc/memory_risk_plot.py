"""Compare BB-144 risk estimates on identical solved first lists."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .memory_plot import COLORS, GRID, INK, METHODS, MUTED


def plot_risk(diagnostics: dict, path: Path) -> None:
    """Show observed first-list errors and mean predicted risk by round count and p."""
    cells = [c for c in diagnostics["cells"] if c["code"] == "bb_144"]
    if not cells:
        raise ValueError("Risk diagnostics contain no BB-144 cases")
    arms = sorted({(c["arm"], c["rounds"]) for c in cells})
    limit = max((max(c["wilson95"][1], *(c[m]["mean"] for m in METHODS))
                 for c in cells if c["solved"]), default=1.)
    top, gap, heading, row = 1.88, .14, .47, .82
    height = top + len(cells) * row + len(arms) * (heading + gap) + .88
    fig = Figure(figsize=(15.5, height), facecolor="white")

    def label(x, y, s, size=11, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, s, ha=align, va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal")

    def band(y, h, color):
        fig.add_artist(Rectangle((.014, 1 - (y + h) / height), .972, h / height,
                                 lw=0, color=color, zorder=-1))

    label(.026, .37, "BB-144 risk before candidate expansion", 21, INK, True)
    solved = sum(c["solved"] for c in cells)
    label(.026, .78, f"SI1000   /   {solved:,} matched initial OSD solutions", 12)
    handles = [Line2D([], [], marker="D", color=INK, label="Observed risk")]
    handles.extend(Patch(color=c, label=n) for c, n in zip(COLORS, ("v0.9.0   Transfer", "v1.0.0   Memory")))
    fig.legend(handles=handles, ncols=3, loc="center right", bbox_to_anchor=(.98, 1 - .53 / height),
               frameon=False, labelcolor=INK, fontsize=12, handlelength=1.25, columnspacing=1.4)
    for x, title, unit, align in (
        (.026, "Physical p", "SI1000", "left"),
        (.213, "Wrong / solved", "First lists", "right"),
        (.361, "Observed risk", "Wilson 95% CI", "right"),
        (.398, "Probability of a wrong logical class", "Observed interval and mean predictions", "left"),
        (.882, "v0.9.0", "Mean risk", "right"),
        (.973, "v1.0.0", "Mean risk", "right"),
    ):
        label(x, 1.28, title, 12.5, INK, True, align)
        label(x, 1.6, unit, align=align)

    for arm, rounds in arms:
        rows = sorted((c for c in cells if (c["arm"], c["rounds"]) == (arm, rounds)), key=lambda c: c["p"])
        band(top, heading, INK)
        policy = "Fixed" if arm == "fixed" else "Code distance"
        label(.026, top + heading / 2, f"{rounds} rounds   /   {policy}", 12, "white", True)
        top += heading
        h = len(rows) * row
        ax = fig.add_axes([.387, 1 - (top + h) / height, .395, h / height])
        ax.set(ylim=(len(rows) - .5, -.5), yticks=[], xlim=(-.03 * limit, 1.06 * limit))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(PercentFormatter(1.))
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=MUTED, labelbottom=(arm, rounds) == arms[-1])
        ax.patch.set_alpha(0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTED, lw=1)
        for i, c in enumerate(rows):
            y = top + (i + .5) * row
            if i % 2:
                band(y - row / 2, row, "#F3F7FB")
            label(.026, y, f"{c['p']:.2%}", 12, INK, True)
            label(.213, y, f"{c['wrong']:,} / {c['solved']:,}", 12, INK, align="right")
            if not c["solved"]:
                label(.361, y, "No solved lists", align="right")
                continue
            observed = c["wrong"] / c["solved"]
            lo, hi = c["wilson95"]
            label(.361, y - .13, f"{observed:.3%}", 12, INK, True, "right")
            label(.361, y + .13, f"[{lo:.3%}, {hi:.3%}]", 10.5, align="right")
            ax.hlines(i, lo, hi, color=INK, lw=2)
            ax.plot(observed, i, "D", color=INK, ms=8, mec="white")
            for k, (method, color, x) in enumerate(zip(METHODS, COLORS, (.882, .973))):
                mean = c[method]["mean"]
                ax.barh(i + (k - .5) * .48, mean, color=color, height=.18)
                value = "<0.001%" if 0. < mean < .00001 else f"{mean:.3%}"
                label(x, y, value, 12, color, True, "right")
        top += h + gap
    label(.026, height - .32, "Diamonds show the fraction of initial solutions with the wrong logical class. "
          "Bars show each model’s mean prediction for those same probes.")
    fig.savefig(path, dpi=160)
