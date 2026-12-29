"""Render the v0.4.0 comparison from the recorded held-out decoder trials."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, MUTED = "#142D46", "#49627A"
FIXED, ADAPTIVE = "#8196B1", "#007E70"


def plot_report(report: dict, path: Path) -> None:
    """Compare matched decode times, paired LER differences and BP risk flags."""
    cases = report["cells"]
    if not cases:
        raise ValueError("The adaptive report has no cases")

    n = len(cases)
    row, top, bottom = .79, 2.07, 1.30
    height = top + n * row + bottom
    fig = Figure(figsize=(13.8, height), facecolor="white")
    fig.text(.031, 1 - .44 / height, "Adaptive Relay-LSD vs. Relay-LSD without C₄ damping",
             fontsize=22, weight="bold", color=INK)
    shots = {c["shots"] for c in cases}
    count = (f"{next(iter(shots)):,} paired shots per case" if len(shots) == 1
             else f"{sum(c['shots'] for c in cases):,} paired shots in total")
    fig.text(.032, 1 - .82 / height, f"SI1000    /    Z basis    /    3 rounds    /    {count}",
             fontsize=12, color=MUTED)
    fig.legend(handles=[Patch(color=FIXED, label="v0.3.0   ·   Fixed β = 0"),
                        Patch(color=ADAPTIVE, label="v0.4.0   ·   Adaptive")],
               loc="center left", bbox_to_anchor=(.741, 1 - .54 / height),
               frameon=False, fontsize=12, labelcolor=INK, handlelength=1.4)

    def header(x, title, subtitle, align="left"):
        fig.text(x, 1 - 1.41 / height, title, ha=align, fontsize=13, color=INK, weight="bold")
        fig.text(x, 1 - 1.78 / height, subtitle, ha=align, fontsize=10.5, color=MUTED)

    header(.032, "Circuit", "Schedule and noise")
    header(.219, "Decoding time", "µs per shot")
    header(.463, "Speedup", "Fixed / adaptive", "center")
    header(.542, "Block LER change", "Adaptive − fixed, percentage points")
    header(.786, "Δ", "Estimate", "center")
    header(.870, "Recall", "BP errors", "center")
    header(.952, "Precision", "BP flags", "center")

    timing = fig.add_axes([.219, bottom / height, .19, n * row / height])
    forest = fig.add_axes([.542, bottom / height, .197, n * row / height])
    for ax in (timing, forest):
        ax.set_ylim(n - .5, -.5)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.patch.set_alpha(0)
        ax.grid(axis="x", color="#DFE7EE", linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)

    times = np.array([[c["decoders"][m]["us_per_shot"] for m in ("off", "adaptive")]
                      for c in cases])
    timing.set_xlim(0, 1.33 * times.max())
    timing.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for i, color in enumerate((FIXED, ADAPTIVE)):
        bars = timing.barh(np.arange(n) + (i - .5) * .32, times[:, i], height=.25, color=color)
        timing.bar_label(bars, labels=[f"{t:.1f}" for t in times[:, i]],
                         padding=4, fontsize=10, color=INK)

    bounds = [c["effect"][k] for c in cases for k in ("ci95_low", "ci95_high")]
    limit = max(map(abs, bounds)) * 110 or 1
    forest.set_xlim(-limit, limit)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    forest.axvline(0, color="#6A819A", linewidth=1.2)

    def percent(num, den):
        return f"{num / den:.1%}" if den else "—"

    for i, case in enumerate(cases):
        y = 1 - (top + (i + .5) * row) / height
        if i % 2 == 0:
            fig.add_artist(Rectangle((.018, y - row / height / 2), .967, row / height,
                                     color="#F1F6FA", lw=0, zorder=-1))
        fig.text(.032, y + .06 / height, case["label"], color=INK, fontsize=11.5, weight="bold")
        fig.text(.032, y - .21 / height, f"p = {case['p']:g}", fontsize=10.5, color=MUTED)
        effect = case["effect"]
        delta = 100 * effect["delta"]
        color = ADAPTIVE if delta < 0 else "#B2471D" if delta > 0 else MUTED
        forest.hlines(i, 100 * effect["ci95_low"], 100 * effect["ci95_high"], color=color, lw=2)
        forest.plot(delta, i, "o", ms=7, mec="white", mew=.8, color=color)
        estimate = (f"{delta:+.2f}" if delta else "0.00") + ("*" if effect["p_holm"] < .05 else "")
        risk = case["decoders"]["adaptive"]["risk"]
        tp = risk["tp"]
        for x, label, shade in (
            (.463, f"{times[i, 0] / times[i, 1]:.2f}×", INK),
            (.786, estimate, color),
            (.870, percent(tp, tp + risk["fn"]), INK),
            (.952, percent(tp, tp + risk["fp"]), INK),
        ):
            fig.text(x, y, label, ha="center", va="center", fontsize=11.5, weight="bold", color=shade)

    fig.text(.032, .55 / height, "Negative Δ means fewer logical failures. Lines show pointwise "
             "95% paired intervals.    * Holm-adjusted p < 0.05.", fontsize=11, color=MUTED)
    fig.text(.032, .23 / height, "Among BP and Relay exits, recall measures the share of errors "
             "flagged. Precision measures the share of flags that were errors.", fontsize=11, color=MUTED)
    fig.savefig(path, dpi=180)
