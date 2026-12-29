"""Plot matched decoder comparisons from the archived ablation report."""

from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_ablation(report: dict, path: Path) -> None:
    """Show absolute block error rates and the paired effect of four-cycle damping."""
    methods = ("bp_osd", "bp_lsd", "off", "c4", "mean", "shuffle")
    labels = ("BP-OSD", "BP-LSD", "Off", "C₄", "Mean", "Shuffle")
    groups: dict[float, list[dict]] = {}
    for cell in report["cells"]:
        groups.setdefault(cell["p"], []).append(cell)
    if not groups:
        raise ValueError("The ablation report contains no cells")

    # Use the same intensity and effect scales for every physical error rate.
    cells = report["cells"]
    vmax = max(c["decoders"][m]["ler"] for c in cells for m in methods) * 100 or 1
    bounds = [c["effects"]["off"][k] for c in cells for k in ("ci95_low", "ci95_high")]
    limit = max(map(abs, bounds)) * 100 * 1.1 or 1
    ticks = MaxNLocator(nbins=5, symmetric=True).tick_values(-limit, limit)
    ticks = ticks[np.abs(ticks) <= limit]
    cmap = LinearSegmentedColormap.from_list("error_rate", ["#F1F6FB", "#88BADD", "#164275"])
    ink, muted = "#142D46", "#49627A"
    better, worse = "#007E70", "#BA481B"

    # Allow fixed space for each schedule row, including runs with just one row.
    top, row, gap = 1.95, .345, .91
    height = top + len(cells) * row + (len(groups) - 1) * gap + 1.15
    fig = Figure(figsize=(12.4, height), facecolor="white")
    code = report["code"].upper().replace("_", "-")
    fig.text(.035, 1 - .42 / height, f"{code}   /   Four-cycle damping across schedules",
             fontsize=21, weight="bold", color=ink)
    shots = {c["shots"] for c in cells}
    sampling = (f"{next(iter(shots)):,} shots per schedule and noise level"
                if len(shots) == 1 else "Paired shots")
    rounds = report["rounds"]
    fig.text(.036, 1 - .78 / height,
             f"{report['noise'].upper()}    /    {report['basis']} basis    /    "
             f"{rounds} round{'s' if rounds != 1 else ''}    /    {sampling}", fontsize=12, color=muted)
    for left, title in ((.035, "Block logical error rate (%)"), (.63, "C₄ − Off (percentage points)")):
        fig.text(left, 1 - 1.32 / height, title, fontsize=15, weight="bold", color=ink)

    for p, group in groups.items():
        n = len(group)
        bottom = 1 - (top + n * row) / height
        heat = fig.add_axes([.134, bottom, .458, n * row / height])
        forest = fig.add_axes([.63, bottom, .266, n * row / height], sharey=heat)
        rates = np.array([[c["decoders"][m]["ler"] for m in methods] for c in group]) * 100
        heat.imshow(rates, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
        names = [c["schedule"] for c in group]
        heat.set_yticks(range(n), [f"{s.title()} D{c['depth']}" if s in ("baseline", "archived", "pilot")
                                   else s for s, c in zip(names, group)])
        heat.set_xticks(range(len(methods)), labels)
        heat.xaxis.tick_top()
        heat.tick_params(length=0, pad=7, labelsize=10.5, colors=ink)
        heat.set_xticks(np.arange(.5, len(methods) - 1), minor=True)
        heat.set_yticks(np.arange(.5, n - 1), minor=True)
        heat.tick_params(which="minor", length=0)
        heat.grid(which="minor", color="white", linewidth=1.6)
        for (i, j), rate in np.ndenumerate(rates):
            heat.text(j, i, f"{rate:.2f}", ha="center", va="center", fontsize=10.5,
                      color="white" if rate > .69 * vmax else ink,
                      weight="bold" if methods[j] in ("off", "c4") else "normal")

        header_y = 1 - (top - .11) / height
        fig.text(.035, header_y, f"p = {p:g}", fontsize=12, weight="bold", color=ink)
        fig.text(.63, header_y, "Lower error", fontsize=10.5, weight="bold", color=better)
        fig.text(.896, header_y, "Higher error", ha="right", fontsize=10.5, weight="bold", color=worse)
        fig.text(.934, header_y, "Δ", fontsize=11, weight="bold", color=ink)
        forest.set_xlim(-limit, limit)
        forest.set_xticks(ticks)
        forest.set_xticklabels([f"{t:g}" for t in ticks])
        forest.tick_params(which="both", length=0, pad=6, labelsize=10, colors=muted, labelleft=False)
        forest.grid(axis="x", color="#E4EBF1")
        forest.axvline(0, color="#657F95", linewidth=1.2)
        for i, c in enumerate(group):
            if i % 2 == 0:
                forest.axhspan(i - .5, i + .5, color="#F6F8FA", zorder=0)
            effect = c["effects"]["off"]
            delta = 100 * effect["delta"]
            color = better if delta < 0 else worse if delta > 0 else muted
            forest.hlines(i, 100 * effect["ci95_low"], 100 * effect["ci95_high"], color=color, lw=2)
            forest.plot(delta, i, "o", color=color, ms=6.5, mec="white", mew=.7)
            star = "*" if effect["p_holm"] < .05 else ""
            value = f"{delta:+.2f}" if delta else "0.00"
            forest.text(1.16, i, value + star, transform=forest.get_yaxis_transform(),
                        ha="center", va="center", fontsize=10.5, weight="bold", color=color)
        for ax in (heat, forest):
            ax.spines[:].set_visible(False)
        top += n * row + gap

    fig.text(.035, .49 / height, f"Relay-LSD gains    /    Off (β = 0)    ·    C₄ (β = {report['beta']:g})"
             "    ·    Mean (constant gain)    ·    Shuffle (within strata)", fontsize=10.5, color=muted)
    fig.text(.035, .20 / height, "Lines show pointwise 95% paired intervals. "
             "Positive Δ means higher error with damping.    * Holm-adjusted p < 0.05.",
             fontsize=10.5, color=muted)
    fig.savefig(path, dpi=180)
