"""Matched streaming outcomes and finite-size tests for the v1.2 experiments."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from matplotlib.transforms import offset_copy
import numpy as np

from .benchmark import wilson_ci95
from .refined_plot import _band, _label, _name, _panel, _rate
from .transfer_plot import GRID, INK, MUTED, _distance


SERIES = {"bb_72": ("#2864B5", "o"), "bb_144": ("#007A68", "s"), "bb_288": ("#A84A17", "^")}


def _curves(ax, cells, fit_max_p=None):
    """Keep zero counts on linear axes and show upper bounds on log axes."""
    limits = {}
    for code, (color, marker) in SERIES.items():
        group = sorted((c for c in cells if c["code"] == code), key=lambda c: c["p"])
        if not group:
            continue
        x = np.array([c["p"] for c in group])
        counts = [(c["failures"], c["shots"]) for c in group]
        y = np.array([k / n for k, n in counts])
        lo, hi = np.array([wilson_ci95(k, n) for k, n in counts]).T
        if fit_max_p is None:
            ax.errorbar(x, y, yerr=np.maximum(0., [y - lo, hi - y]), color=color, marker=marker,
                        lw=2, ms=7, mec="white", elinewidth=1.25, capsize=3)
            continue
        ok = y > 0
        ax.vlines(x[ok], lo[ok], hi[ok], color=color, lw=1.3)
        ax.plot(x, np.where(ok, y, np.nan), color=color, marker=marker, lw=2, ms=7, mec="white")
        for p, bound in zip(x[~ok], hi[~ok]):
            limits.setdefault((p, bound), []).append(color)
    # Separate coincident upper limits in display space, not in the data.
    for (p, bound), colors in limits.items():
        for i, color in enumerate(colors):
            shift = 8 * (i - (len(colors) - 1) / 2)
            transform = offset_copy(ax.transData, x=shift, units="points", fig=ax.figure)
            ax.plot(p, bound, "v", color=color, ms=8, mec="white", transform=transform)
    if fit_max_p is not None:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0.)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.set_ylabel("Block logical error rate", fontsize=12, color=INK, labelpad=9)
    ax.set_xlabel("Physical error rate  p", fontsize=12, color=INK, labelpad=10)
    left, right = ax.get_xlim()
    # Keep ticks on measured rates without overlapping densely sampled labels.
    ticks = []
    for x in sorted({c["p"] for c in cells}):
        if not ticks or x - ticks[-1] > .085 * (right - left):
            ticks.append(x)
    ax.set_xticks(ticks, [_rate(p) for p in ticks], fontsize=10.5)
    if fit_max_p is not None and fit_max_p > left:
        ax.axvspan(left, min(fit_max_p, right), color="#E7F1FA", zorder=-1)
        ax.set_xlim(left, right)


def _distances(fig, report):
    _band(fig, .566, 1.14, .42, 2.53, "#F2F7FB")
    _label(fig, .582, 1.43, "Effective distance proxy", 15, INK, True)
    _label(fig, .582, 1.78, "Twice the log–log slope with 95% profile intervals", 11)
    _label(fig, .582, 2.16, "Code", 11, MUTED, True)
    fits = report["scaling"]["fits"]
    extended = report.get("extended_fits")
    columns = [(.8 if extended else .969, fits, report["fit_max_p"])]
    if extended:
        columns.append((.969, extended, report.get("extended_max_p", .0045)))
    for x, _, cutoff in columns:
        _label(fig, x, 2.16, f"p ≤ {_rate(cutoff)}", 11, MUTED, True, "right")
    codes = [c for c in SERIES if c in fits]
    for i, code in enumerate(codes):
        y = 2.55 + .38 * i
        _label(fig, .582, y, _name(code), 12, SERIES[code][0], True)
        for x, results, _ in columns:
            _label(fig, x, y, _distance(results[code]), 11.5, INK, align="right")


def _joint_fit(fig, scaling):
    _band(fig, .566, 3.82, .42, 2.58, "#F2F7FB")
    _label(fig, .582, 4.11, "Common crossing model", 15, INK, True)
    for x, title, align in ((.582, "Fit range", "left"), (.716, "Fit check", "left"),
                            (.858, "GOF p", "right"), (.969, "Crossing", "right")):
        _label(fig, x, 4.52, title, 11, MUTED, True, align)
    for i, fit in enumerate([scaling["joint"], *scaling["sensitivity"].values()]):
        y = 4.91 + .385 * i
        rates = "–".join(_rate(p) for p in fit["range"]) or "—"
        _label(fig, .582, y, rates, 11.4, INK, i == 0)
        supported = fit["status"] == "ok"
        label = "Pass" if supported else fit["status"].capitalize()
        _label(fig, .716, y, label, 11.4, "#007A68" if supported else "#994814", i == 0)
        p = fit["gof_p"]
        value = "—" if p is None else "<0.001" if p < .001 else f"{p:.3f}"
        _label(fig, .858, y, value, 11.4, INK, i == 0, "right")
        estimate = f"{fit['pc']:.3%}" if supported else "—"
        _label(fig, .969, y, estimate, 11.4, INK, i == 0, "right")
    joint = scaling["joint"]
    if joint["status"] == "ok":
        lo, hi = joint["pc_ci95"]
        footer = f"Full range crossing, 95% profile interval  [{lo:.3%}, {hi:.3%}]"
    else:
        footer = "The full fit does not support a common crossing estimate."
    _label(fig, .582, 6.11, footer, 11)


def _scaling_figure(report, title):
    cells, scaling = report["cells"], report["scaling"]
    codes = {c["code"] for c in cells}
    if not cells or codes != set(scaling["fits"]) or not codes <= SERIES.keys():
        raise ValueError("Expected matching BB-72, BB-144 or BB-288 curves and fits")
    fig = Figure(figsize=(15.5, 7.1), facecolor="white")
    _label(fig, .024, .36, title, 21, INK, True)
    _label(fig, .025, .78, f"SI1000   /   {report['rounds']} rounds   /   12 logical qubits   /   "
           f"{sum(c['shots'] for c in cells):,} shots", 12)
    handles = [Line2D([], [], color=color, marker=marker, ms=7, lw=2, label=_name(code))
               for code, (color, marker) in SERIES.items() if code in codes]
    fig.legend(handles=handles, ncols=len(handles), loc="center right", bbox_to_anchor=(.985, .92),
               frameon=False, labelcolor=INK, fontsize=12)
    _joint_fit(fig, scaling)
    return fig


def plot_scaling(report: dict, path: Path) -> None:
    """Show observed fixed-round curves alongside joint model diagnostics."""
    fig = _scaling_figure(report, "Finite-size scaling at fixed round count")
    _curves(_panel(fig, .083, 1.26, .45, 4.42), report["cells"], report["fit_max_p"])
    _distances(fig, report)
    _label(fig, .025, 6.81, "Shading marks the primary fit range. Whiskers show 95% Wilson intervals. "
           "Downward triangles show upper limits at zero failures, offset when tied. GOF measures goodness of fit.", 10.6)
    fig.savefig(path, dpi=160)


def plot_followup(report: dict, path: Path) -> None:
    """Show pairwise reversals on an independent grid with a linear LER axis."""
    fig = _scaling_figure(report, "Independent check of finite-size crossings")
    _curves(_panel(fig, .083, 1.26, .45, 4.42), report["cells"])
    _band(fig, .566, 1.14, .42, 2.53, "#F2F7FB")
    _label(fig, .582, 1.43, "Pairwise crossings", 15, INK, True)
    for x, title, align in ((.582, "Code pair", "left"), (.683, "Bracket", "left"),
                            (.876, "Status", "right"), (.969, "Crossing", "right")):
        _label(fig, x, 1.84, title, 11, MUTED, True, align)
    for i, row in enumerate(report["scaling"]["crossings"]):
        y = 2.23 + i * .385
        pair = " / ".join(code.split("_")[1] for code in row["codes"])
        limits = "–".join(_rate(p) for p in row["bracket"] or []) or "—"
        value = f"{row['p']:.3%}" if row["p"] is not None else "—"
        _label(fig, .582, y, pair, 11.5, INK, True)
        _label(fig, .683, y, limits, 11.3, INK)
        _label(fig, .876, y, row["status"].capitalize(), 11.3, INK, align="right")
        _label(fig, .969, y, value, 11.5, INK, align="right")
    _label(fig, .582, 3.39, "Uncertain pairs have overlapping intervals at a bracket endpoint.", 10.8)
    _label(fig, .025, 6.81, "Whiskers show pointwise 95% Wilson intervals. Lines join sampled rates. "
           "Pairwise crossings use interpolation in log p. GOF measures goodness of fit.", 10.6)
    fig.savefig(path, dpi=160)


def _comparison(cell, width):
    """Count every window, including a forced short tail, in the denominator."""
    widths = cell["widths"]
    n = sum(widths.values())
    if n < cell["shots"]:
        raise ValueError("Missing adaptive windows")
    wide = sum(v for k, v in widths.items() if int(k) == width) / n
    old, new = (cell["us_per_shot"][m] / 1000 for m in ("fixed", "adaptive"))
    if min(old, new) <= 0:
        raise ValueError("Expected positive decoding times")
    return wide, old, new, new / old - 1


def plot_continuous(report: dict, path: Path) -> None:
    """Compare block outcomes, empirical window widths and matched decoding times."""
    cells = sorted(report["cells"], key=lambda c: (int(c["code"].split("_")[1]), c["rounds"], c["p"]))
    if not cells:
        raise ValueError("No paired records")
    low, high = report["min_width"], report["max_width"]
    rows = [_comparison(c, high) for c in cells]
    top, row = 1.99, .61
    body = row * len(cells)
    height = top + body + 1.1
    fig = Figure(figsize=(15.5, height), facecolor="white")
    _label(fig, .024, .36, "Fixed and adaptive decoding windows", 21, INK, True)
    _label(fig, .025, .78, f"SI1000   /   {sum(c['shots'] for c in cells):,} paired records   /   "
           f"{len(cells)} circuit and noise settings", 12)
    _label(fig, .978, .54, f"v{report.get('control', '1.1.0')}   Fixed W6     →     v{report.get('getqldpc', '1.2.0')}   Adaptive W{low}–{high}", 13, INK, True, "right")
    _band(fig, .012, 1.09, .976, top - 1.09, INK)
    for x, title, unit, align in (
        (.022, "Code", "Rounds", "left"),
        (.161, "Noise", "p", "right"),
        (.226, "Shots", "Paired", "right"),
        (.341, "Failures", "Fixed → adaptive", "right"),
        (.365, "Change in block LER", "Paired 95% interval", "left"),
        (.601, "Δ LER", "pp", "right"),
        (.675, f"W{high}", "Share", "right"),
        (.829, "ms per record", "Fixed → adaptive", "right"),
        (.852, "Time change", "Relative to fixed", "left"),
    ):
        _label(fig, x, 1.38, title, 12, "white", True, align)
        _label(fig, x, 1.72, unit, 10.7, "#DEEBF3", align=align)

    errors = _panel(fig, .365, top, .173, body)
    timing = _panel(fig, .852, top, .063, body)
    limit = max(abs(c["effect"][key]) for c in cells for key in ("ci95_low", "ci95_high")) * 110
    time_limit = max(.05, 1.08 * max(abs(r[3]) for r in rows))
    for ax, bound, ticks in ((errors, limit, 4), (timing, time_limit, 3)):
        ax.set(ylim=(len(cells) - .5, -.5), xlim=(-bound, bound), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks, symmetric=True))
        ax.axvline(0, color=MUTED, lw=1.1)
        ax.tick_params(labelsize=10)
    timing.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    for i, (cell, (share, old, new, change)) in enumerate(zip(cells, rows)):
        y = top + row * (i + .5)
        if i % 2:
            _band(fig, .012, y - row / 2, .976, row, "#F2F7FB")
        _label(fig, .022, y - .115, _name(cell["code"]), 12, INK, True)
        _label(fig, .022, y + .115, f"{cell['rounds']} rounds", 10.5)
        e = cell["effect"]
        errors.hlines(i, 100 * e["ci95_low"], 100 * e["ci95_high"], color=INK, lw=1.8)
        errors.plot(100 * e["delta"], i, "o", color=INK, mec="white", ms=8)
        shift = f"{100 * e['delta']:+.2f}".replace("-", "−") if abs(e["delta"]) >= .00005 else "0.00"
        before, after = (cell["failures"][m] for m in ("fixed", "adaptive"))
        for x, value in (
            (.161, _rate(cell["p"])), (.226, f"{cell['shots']:,}"),
            (.341, f"{before:,} → {after:,}"), (.601, shift), (.675, f"{share:.1%}"),
            (.829, f"{old:,.2f} → {new:,.2f}"),
        ):
            _label(fig, x, y, value, 11.5, INK, align="right")
        color = "#007A68" if change <= 0 else "#A84A17"
        timing.barh(i, change, height=.46, color=color)
        value = f"{change:+.1%}".replace("-", "−") if abs(change) >= .0005 else "0.0%"
        _label(fig, .978, y, value, 11.6, color, True, "right")
    _label(fig, .023, height - .51, "Negative changes favor adaptive decoding. Block logical error rate (LER) "
           "differences use percentage points (pp). Intervals are pointwise.", 11)
    _label(fig, .023, height - .22, f"W{high} share counts width-{high} windows among all adaptive windows, "
           "including the final window. Times cover complete records.", 11)
    fig.savefig(path, dpi=160)
