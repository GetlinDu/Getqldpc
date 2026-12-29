"""Render the README figure from the archived paired decoder timings."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SERIES = {
    "v0.1.1": ("v0.1.1   ·   1 worker", "#8999B0"),
    "v0.2.0": ("v0.2.0   ·   1 worker", "#008375"),
    "v0.2.0_x4": ("v0.2.0   ·   4 workers", "#345CCC"),
}
INK = "#142D46"
MUTED = "#49627A"


def draw(data: dict, path: Path) -> None:
    points = data["points"]
    memory = next(p for p in points if "peak_traced_bytes" in p)
    shots = sum(len(p["trials"]) for p in points) * data["shots_per_seed"]
    assert all(p["prediction_mismatches"] == 0 for p in points)
    fig = Figure(figsize=(12.4, 6.1), facecolor="white")
    fig.text(.038, .905, "BB-36 decoding performance", fontsize=23, weight="bold", color=INK)
    fig.text(.039, .842, "Cycle-Relay-LSD    /    SI1000    /    3 rounds    /    Z basis",
             fontsize=12, color=MUTED)
    fig.text(.964, .911, f"Identical predictions across versions on {shots:,} shots",
             fontsize=13, weight="bold", color=SERIES["v0.2.0"][1], ha="right")
    fig.legend(handles=[Patch(facecolor=c, label=label) for label, c in SERIES.values()],
               loc="upper left", bbox_to_anchor=(.031, .813), ncol=3, frameon=False,
               fontsize=11.5, handlelength=1.3, handleheight=.92, columnspacing=2, labelcolor=INK)
    timing = fig.add_axes([.082, .195, .515, .437])
    peak = fig.add_axes([.688, .195, .275, .437])
    for ax, title, note in (
        (timing, "Batch decoding time", "Median µs per shot, lower is better"),
        (peak, "Peak traced allocation", f"MiB at p = {memory['p']:g}, lower is better"),
    ):
        ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=14, color=INK, weight="bold")
        ax.text(0, 1.08, note, transform=ax.transAxes, fontsize=11, color=MUTED)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#E1E8F0", linewidth=.9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#ADBBCA")
        ax.tick_params(length=0, pad=8, labelcolor=MUTED, labelsize=10.5)

    x = np.arange(len(points))
    for i, (key, (_, color)) in enumerate(SERIES.items()):
        times = [p["median_us_per_shot"][key] for p in points]
        bars = timing.bar(x + (i - 1) * .255, times, width=.224, color=color)
        timing.bar_label(bars, labels=[f"{t:,.0f}" for t in times],
                         padding=4, fontsize=10, color=INK, weight="bold")
        mib = memory["peak_traced_bytes"][key] / 2**20
        bar = peak.bar(i, mib, width=.67, color=color)
        peak.bar_label(bar, labels=[f"{mib:.2f}"], padding=4, fontsize=11, color=INK, weight="bold")
    timing.set_xticks(x, [f"p = {p['p']:g}" for p in points])
    peak.set_xticks(range(3), ["v0.1.1\n1 worker", "v0.2.0\n1 worker", "v0.2.0\n4 workers"])
    for ax in (timing, peak):
        ax.margins(y=.16, x=.065)
    fig.text(.039, .041,
             f"{data['shots_per_seed']:,} shots per batch   ·   {len(data['sampler_seeds'])} seeds   ·   "
             f"{data['repeats']} timed runs per seed   ·   Fixed schedule and decoder parameters",
             fontsize=10.5, color=MUTED)
    fig.savefig(path, dpi=180)


if __name__ == "__main__":
    from study_io import add_paths, destination

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    source = args.input_dir or RESULTS
    output = destination(parser, args, ["decoder_v020.png"])
    draw(json.loads((source / "decoder_v020.json").read_text(encoding="utf-8")),
         output / "decoder_v020.png")
