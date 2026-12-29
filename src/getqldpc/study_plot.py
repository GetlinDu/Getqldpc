"""Failure counts for window, confirmation and long-run studies without timings."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .benchmark import wilson_ci95


def plot_record_failures(report: dict, path: Path) -> None:
    """Show the sample sizes and uncertainty of whole-record failure rates."""
    cells = report["cells"]
    methods = report.get("methods", ["continuous"])
    labels = {"w4": "Window 4", "w6": "Window 6", "fixed": "Fixed width",
              "adaptive": "Adaptive + retry"}
    if not cells or not methods:
        raise ValueError("Expected at least one record group and method")
    width = max(9, 3.7 + 3.1 * len(methods))
    height = 2.15 + .56 * len(cells)
    fig = Figure(figsize=(width, height), facecolor="white")
    ink, muted = "#142D46", "#586D80"
    fig.text(.25 / width, 1 - .37 / height, f"Whole-record failures  /  {report['noise'].upper()}",
             size=17, color=ink, weight="bold")
    fig.text(.25 / width, 1 - .71 / height,
             "Each row is one group of records. Counts show failures / records. Whiskers show pointwise 95% Wilson intervals.",
             color=muted, size=10)
    fig.subplots_adjust(left=3.35 / width, right=1 - 1.05 / width, top=1 - 1.32 / height,
                        bottom=.68 / height, wspace=.68)
    axes = fig.subplots(1, len(methods), sharex=True, sharey=True, squeeze=False)[0]
    groups = [f"#{c['index']}   {c['code'].upper().replace('_', '-')}   {c['rounds']} rounds   p={c['p']:.2%}"
              for c in cells]
    axes[0].set_yticks(range(len(cells)), groups)
    axes[0].set_ylim(len(cells) - .5, -.5)
    upper = 0.
    for ax, method in zip(axes, methods, strict=True):
        ax.set_title(labels.get(method, method.title()), color=ink, weight="bold", pad=9)
        for i, cell in enumerate(cells):
            counts, n = cell["failures"], cell["shots"]
            k = counts[method] if isinstance(counts, dict) else counts
            if not 0 <= k <= n or n == 0:
                raise ValueError("Invalid failure and record counts")
            lo, hi = wilson_ci95(k, n)
            upper = max(upper, hi)
            ax.hlines(i, lo, hi, color=muted, lw=1.5)
            ax.plot(k / n, i, "o", color="#007A68", mec="white", ms=8, clip_on=False)
            ax.text(1.04, i, f"{k:,} / {n:,}", transform=ax.get_yaxis_transform(),
                    color=ink, fontsize=10, va="center")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCE5EE")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
    axes[0].set_xlim(0, min(1., 1.05 * upper))
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].xaxis.set_major_formatter(PercentFormatter(1., decimals=1 if upper < .1 else 0))
    fig.text(.5, .11 / height, "Fraction of records with at least one incorrect logical bit",
             ha="center", color=ink)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=.22)
