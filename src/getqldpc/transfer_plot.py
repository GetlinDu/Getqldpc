"""Plot the SI1000 scaling sweep and paired v0.8 / v0.9 comparison."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np

INK, MUTED, GRID = "#122D45", "#475F77", "#DCE5EE"
COLORS = {"bb_36": "#2765B4", "bb_90": "#B2581C", "bb_144": "#007A68"}
METHODS = ("calibrated", "transfer")


def _name(code):
    return code.upper().replace("_", "-")


def _curves(ax, cells):
    """Show zero-failure samples as upper bounds, never as measured positive rates."""
    ticks = set()
    handles = []
    for code, color in COLORS.items():
        cases = sorted((c for c in cells if c["noise"] == "si1000" and c["code"] == code),
                       key=lambda c: c["p"])
        if not cases:
            continue
        p = np.array([c["p"] for c in cases])
        ticks.update(p)
        handles.append(Line2D([], [], color=color, label=_name(code), lw=3))
        for j, method in enumerate(METHODS):
            rows = [c["decoders"][method] for c in cases]
            rate = np.array([r["ler"] for r in rows])
            high = np.array([r["ci95_high"] for r in rows])
            ok = rate > 0.
            if j:
                low = np.array([r["ci95_low"] for r in rows])
                ax.vlines(p[ok], low[ok], high[ok], color=color, alpha=.8)
            ax.plot(p, np.where(ok, rate, np.nan), "-" if j else "--", color=color,
                    lw=1.8, marker="o", ms=5 if j else 10, mew=1.4, mfc=color if j else "white")
            ax.plot(p[~ok], high[~ok], "v", color=color, ms=5 if j else 10, mfc=color if j else "white")
    ax.set(xscale="log", yscale="log", xlabel="Physical error rate  p", ylabel="Block logical error rate")
    ax.set_xticks(sorted(ticks), [f"{p:.2%}" for p in sorted(ticks)])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
    ax.legend(handles=handles, frameon=False, ncols=3, fontsize=12, labelcolor=INK,
              loc="lower left", bbox_to_anchor=(-.01, 1.02), borderaxespad=0, handlelength=1.4)


def _distance(fit):
    if fit["d_eff"] is None:
        return fit["status"].capitalize()
    return f"{fit['d_eff']:.2f}  [{fit['ci95_low']:.2f}, {fit['ci95_high']:.2f}]"


def _crossing(entry):
    if entry["p"] is None:
        return entry["status"].capitalize()
    suffix = " †" if entry["status"] != "resolved" else ""
    return f"{entry['p']:.3%}{suffix}"


def plot_report(report: dict, path: Path) -> None:
    """Plot finite-size estimates and pooled comparisons directly from the saved report."""
    cells = report["cells"]
    if not cells:
        raise ValueError("The transfer report has no cases")
    scaling = [report["scaling"][m] for m in METHODS]
    codes = sorted(report["by_code"], key=lambda key: int(key.split("_")[1]))
    groups = [report["by_code"][k] for k in codes] + [report["pooled"]]
    top, row = 7.35, .47
    height = top + len(groups) * row + 1.0
    fig = Figure(figsize=(15.5, height), facecolor="white")

    def text(x, y, s, size=11.5, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, s, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def band(x, y, w, h, color):
        fig.add_artist(Rectangle((x, 1 - (y + h) / height), w, h / height, color=color, lw=0, zorder=-1))

    def panel(x, y, w, h):
        ax = fig.add_axes([x, 1 - (y + h) / height, w, h / height])
        ax.tick_params(which="both", length=0, labelsize=10.8, pad=7, colors=MUTED)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set(color=INK, size=12)
            axis.labelpad = 8
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.patch.set_alpha(0)
        ax.grid(color=GRID, lw=.85)
        return ax

    text(.025, .37, "Logical error scaling across BB code sizes", 22, INK, True)
    text(.026, .8, f"SI1000   /   {sum(c['shots'] for c in cells):,} paired shots   /   "
         f"{len(cells)} combinations of code size and error rate", 12)
    handles = [Line2D([], [], lw=2, color=INK, ls="--" if j == 0 else "-", marker="o",
                      ms=9 if j == 0 else 6, mfc="white" if j == 0 else INK, label=name)
               for j, name in enumerate(("v0.8.0   Calibrated", "v0.9.0   Transfer"))]
    fig.legend(handles=handles, ncols=2, loc="center right", bbox_to_anchor=(.98, 1 - .52 / height),
               frameon=False, fontsize=12, labelcolor=INK)

    _curves(panel(.085, 1.65, .45, 3.77), cells)
    text(.085, 6.24, "Whiskers show 95% Wilson intervals for v0.9. Triangles mark upper bounds at zero failures.", 10.4)
    band(.58, 1.12, .403, 5.30, "#F2F6FA")
    fits = [(_name(code), COLORS[code], [_distance(s["fits"][code]) for s in scaling])
            for code in scaling[0]["fits"]]
    crossings = [(" / ".join(k.split("_")[1] for k in pair[0]["codes"]), INK, list(map(_crossing, pair)))
                 for pair in zip(*(s["crossings"] for s in scaling), strict=True)]
    for block, (title, unit, label, rows) in enumerate((
        ("Effective distance proxy", f"Twice the log–log slope for p ≤ {report['fit_max_p']:.2%}, with 95% intervals", "Code", fits),
        ("Finite-size crossings", "† Wilson intervals overlap at one or both ends of the bracket.", "Pair", crossings),
    )):
        y = 1.43 + block * 2.51
        text(.595, y, title, 14.5, INK, True)
        text(.595, y + .36, unit, 10.8)
        text(.595, y + .80, label, 11, MUTED, True)
        for x, col in ((.733, "v0.8.0"), (.89, "v0.9.0")):
            text(x, y + .80, col, 11, MUTED, True, "center")
        for i, (name, color, values) in enumerate(rows):
            yy = y + 1.20 + .4 * i
            text(.595, yy, name, 12, color, True)
            for x, value in zip((.733, .89), values):
                text(x, yy, value, 11.3, INK, align="center")

    for x, title, unit, align in (
        (.026, "Code", "Paired shots", "left"), (.198, "Block failures", "v0.8 → v0.9", "right"),
        (.326, "Rescued / new", "vs v0.8", "right"),
        (.365, "Change in block LER", "Percentage points, paired 95% CI", "left"),
        (.648, "Δ LER", "Points", "center"), (.843, "Time per shot", "µs, v0.8 → v0.9", "right"),
        (.967, "Δ time", "Relative", "right"),
    ):
        text(x, top - .57, title, 12.7, INK, True, align)
        text(x, top - .24, unit, 11, MUTED, align=align)

    effects = [g["effects"]["calibrated"] for g in groups]
    limit = max(abs(e[k]) for e in effects for k in ("ci95_low", "ci95_high")) * 110 or 1.
    forest = panel(.365, top, .23, row * len(groups))
    forest.set(xlim=(-limit, limit), ylim=(len(groups) - .5, -.5), yticks=[])
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    forest.axvline(0, color=MUTED, lw=1.3)
    for i, (code, group, e) in enumerate(zip(codes + [None], groups, effects)):
        y = top + (i + .5) * row
        color = COLORS.get(code, INK)
        if code is None or i % 2:
            band(.014, y - row / 2, .97, row, "#E3EEF6" if code is None else "#F4F7FA")
        text(.026, y - .095, _name(code) if code else "All", 11.6, color, True)
        text(.026, y + .11, f"{group['shots']:,}", 10.5)
        f = [group["decoders"][m]["failures"] for m in METHODS]
        text(.198, y, f"{f[0]:,} → {f[1]:,}", 11.8, INK, align="right")
        text(.326, y, f"{e['control_only']:,} / {e['treatment_only']:,}", 11.8, INK, align="right")
        forest.hlines(i, 100 * e["ci95_low"], 100 * e["ci95_high"], color=color, lw=2)
        forest.plot(100 * e["delta"], i, "o", color=color, ms=8, mec="white")
        text(.648, y, f"{100 * e['delta']:+.3f}", 12, color, True, "center")
        timed = [c for c in cells if (code is None or c["code"] == code)
                 and all(c["decoders"][m].get("us_per_shot") for m in METHODS)]
        if timed:
            a, b = [np.average([c["decoders"][m]["us_per_shot"] for c in timed],
                               weights=[c["shots"] for c in timed]) for m in METHODS]
            text(.843, y, f"{a:,.1f} → {b:,.1f}", 11.8, INK, align="right")
            text(.967, y, f"{b / a - 1:+.1%}", 12, INK, True, "right")

    text(.026, height - .27, "Negative changes favor v0.9. Time is the shot-weighted mean of per-case medians. "
         "Each row pools the sampled physical error rates for that code.", 11)
    fig.savefig(path, dpi=160)


def plot_diagnostics(diagnostics: dict, budget: dict, path: Path) -> None:
    """Compare first-list reliability and ranking outcomes on one paired archive."""
    if diagnostics["shots_sha256"] != budget["shots_sha256"]:
        raise ValueError("Risk and budget reports refer to different shot archives")
    codes = sorted(diagnostics["by_code"], key=lambda k: int(k.split("_")[1]))
    scores = [diagnostics["by_code"][k] for k in codes] + [diagnostics["pooled"]]
    groups = [budget["by_code"][k] for k in codes] + [budget["pooled"]]
    ranks = ("bp", "balanced", "prior")
    counts = np.array([[g["decoders"][k]["failures"] for k in ranks] for g in groups])
    delta = counts - counts[:, 1:2]
    top, row = 1.75, .73
    height = top + row * len(groups) + .8
    fig = Figure(figsize=(15.5, height), facecolor="white")

    def label(x, y, value, size=11.5, color=MUTED, bold=False, align="left"):
        fig.text(x, 1 - y / height, value, va="center", ha=align, color=color,
                 fontsize=size, weight="bold" if bold else "normal")

    def panel(x, w):
        ax = fig.add_axes([x, .8 / height, w, row * len(groups) / height])
        ax.set(ylim=(len(groups) - .5, -.5), yticks=[], xticks=[])
        ax.spines[:].set_visible(False)
        ax.patch.set_alpha(0)
        ax.axvline(0, color=MUTED, lw=1)
        return ax

    label(.024, .34, "First-list risk calibration", 18, INK, True)
    label(.024, .75, f"{scores[-1]['solved']:,} solved OSD lists. BB-144 was held out during fitting.")
    label(.51, .34, "Block failures at equal search budgets", 18, INK, True)
    label(.51, .75, f"{groups[-1]['budget_slots']:,} assignments per strategy on {groups[-1]['expanded']:,} expanded lists.")
    label(.024, 1.42, "Code", 12, INK, True)
    label(.142, 1.42, "Brier score", 12, INK, True)
    label(.463, 1.42, "ECE", 12, INK, True, "right")
    label(.789, 1.27, "Δ failures vs balanced", 12, INK, True)
    label(.789, 1.56, "BP above, prior below", 10.5)
    rank_colors = (COLORS["bb_36"], INK, COLORS["bb_90"])
    for x, title, color in zip((.559, .65, .738), ("BP", "Balanced", "Prior"), rank_colors):
        label(x, 1.42, title, 12, color, True, "right")

    brier, change = panel(.142, .25), panel(.789, .18)
    limit = max(1, abs(delta).max())
    change.set_xlim(-limit * 1.65, limit * 1.65)
    for i, (code, stats) in enumerate(zip(codes + [None], scores)):
        y = top + (i + .5) * row
        bg = {"bb_144": "#E3F4F0", None: "#E6EEF6"}.get(code, "#F4F7FA" if i % 2 else "white")
        fig.add_artist(Rectangle((.014, 1 - (y + row / 2) / height), .97, row / height,
                                 color=bg, lw=0, zorder=-1))
        label(.024, y, _name(code) if code else "All", 12, INK, True)
        for x, count, color in zip((.559, .65, .738), counts[i], rank_colors):
            label(x, y, f"{count:,}", 12.5, color, True, "right")
        for j, (m, color) in enumerate(zip(METHODS, ("#586B92", "#007B6B"))):
            offset = (j - .5) * .4
            label(.127, y + row * offset, ("v0.8", "v0.9")[j], 11, color, True, "right")
            if stats[m] is not None:
                val = stats[m]["brier"]
                bars = brier.barh(i + offset, val, color=color, height=.24)
                brier.bar_label(bars, labels=[f"{val:.5f}"], padding=5, color=color, fontsize=11.5)
                label(.463, y + row * offset, f"{stats[m]['ece']:.2%}", 11.5, color, align="right")
            else:
                label(.154, y + row * offset, "No solved lists", 11, color)
            diff = delta[i, 2 * j]
            bars = change.barh(i + offset, diff, color=rank_colors[2 * j], height=.24)
            change.bar_label(bars, labels=[f"{diff:+,}" if diff else "0"], padding=5,
                             color=rank_colors[2 * j], fontsize=11.5, weight="bold")
    brier.set_xlim(0, 1.4 * brier.get_xlim()[1])
    label(.024, height - .34, "Lower scores are better. ECE uses ten equal-width probability bins.", 11)
    label(.51, height - .34, "Failures include all shots. The budget counts assignments before pruning.", 11)
    fig.savefig(path, dpi=160)
