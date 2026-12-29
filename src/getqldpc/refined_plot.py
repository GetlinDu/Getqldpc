"""SI1000 scaling and matched decoder comparisons for the v1.1 release."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter
import numpy as np

from .benchmark import wilson_ci95
from .transfer_plot import COLORS, GRID, INK, MUTED


METHODS = ("memory", "refined")
VERSIONS = ("v1.0.0   Memory", "v1.1.0   Refined")


def _name(code):
    return code.upper().replace("_", "-")


def _label(fig, x, y, s, size=11.5, color=MUTED, bold=False, align="left"):
    fig.text(x, 1 - y / fig.get_figheight(), s, fontsize=size, color=color,
             ha=align, va="center", weight="bold" if bold else "normal")


def _band(fig, x, y, w, h, color):
    height = fig.get_figheight()
    fig.add_artist(Rectangle((x, 1 - (y + h) / height), w, h / height, color=color, lw=0, zorder=-1))


def _panel(fig, x, y, w, h):
    height = fig.get_figheight()
    ax = fig.add_axes([x, 1 - (y + h) / height, w, h / height])
    ax.tick_params(which="both", length=0, labelsize=11, pad=7, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.patch.set_alpha(0)
    ax.grid(axis="x", color=GRID, lw=.85)
    return ax


def _heading(fig, title, cases, rounds):
    _label(fig, .024, .36, title, 21, INK, True)
    shots = sum(c["shots"] for c in cases)
    settings = "settings" if len(cases) != 1 else "setting"
    _label(fig, .025, .78, f"SI1000   /   {rounds} rounds   /   {shots:,} paired shots   /   "
           f"{len(cases)} code and noise {settings}", 12)


def _rate(p):
    return f"{p:.2%}" if np.isclose(round(p, 4), p) else f"{100 * p:.4g}%"


def _curves(ax, cases, codes, max_p):
    grid = sorted({c["p"] for c in cases})
    for code in codes:
        color = COLORS[code]
        cells = sorted((c for c in cases if c["code"] == code), key=lambda c: c["p"])
        p = np.array([c["p"] for c in cells])
        for j, m in enumerate(METHODS):
            counts = [(c["decoders"][m]["failures"], c["shots"]) for c in cells]
            rate = np.array([k / n for k, n in counts])
            low, high = np.array([wilson_ci95(k, n) for k, n in counts]).T
            positive = rate > 0.
            if j:
                ax.vlines(p[positive], low[positive], high[positive], color=color, alpha=.8)
            style = dict(color=color, ms=5.5 if j else 10, mew=1.5, mfc=color if j else "white")
            ax.plot(p, np.where(positive, rate, np.nan), "-o" if j else "--o", lw=2, **style)
            # A downward marker is an upper limit. Keep it out of the measured line.
            ax.plot(p[~positive], high[~positive], "v", **style)
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Physical error rate  p", color=INK, fontsize=12, labelpad=10)
    ax.set_ylabel("Block logical error rate", color=INK, fontsize=12, labelpad=9)
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if len(grid) == 1:
        ax.set_xlim(.8 * grid[0], 1.25 * grid[0])
    left, right = ax.get_xlim()
    if max_p > left:
        ax.axvspan(left, min(max_p, right), color="#EAF2FA", zorder=-1)
        ax.set_xlim(left, right)
    # Thin crowded ticks in log space without dropping any measured points.
    ticks = [grid[0]]
    for p in grid[1:]:
        if np.log(p / ticks[-1]) > .072 * np.log(right / left):
            ticks.append(p)
    ax.set_xticks(ticks, [_rate(p) for p in ticks], fontsize=10)
    handles = [Line2D([], [], color=COLORS[code], lw=3, label=_name(code)) for code in codes]
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(-.02, 1.025),
              ncols=len(codes), fontsize=12, labelcolor=INK, handlelength=1.4, borderaxespad=0)


def plot_report(report: dict, path: Path) -> None:
    """Show the swept codes only, using the archived profile fits and crossing statuses."""
    old, new = (report["scaling"][m] for m in METHODS)
    codes = [code for code in COLORS if code in old["fits"]]
    if not codes:
        raise ValueError("No SI1000 scaling curves")
    cases = [c for c in report["cells"] if c["code"] in codes and c["noise"] == "si1000"]
    max_p = report["fit_max_p"]
    fig = Figure(figsize=(15.5, 7.3), facecolor="white")
    _heading(fig, "Logical error scaling at fixed round count", cases, report["rounds"])
    handles = [Line2D([], [], color=INK, lw=2, ls="-" if j else "--", marker="o", ms=6 if j else 9,
                      mfc=INK if j else "white", label=name) for j, name in enumerate(VERSIONS)]
    fig.legend(handles=handles, ncols=2, loc="center right", bbox_to_anchor=(.985, .93),
               frameon=False, labelcolor=INK, fontsize=12)
    _curves(_panel(fig, .081, 1.68, .462, 4.14), cases, codes, max_p)

    _band(fig, .578, 1.08, .408, 5.50, "#F3F7FB")
    _label(fig, .594, 1.38, "Effective distance", 15, INK, True)
    _label(fig, .594, 1.73, f"Twice the log–log slope at p ≤ {_rate(max_p)}   ·   95% profile intervals", 11)
    forest = _panel(fig, .671, 1.98, .127, 1.60)
    forest.set(ylim=(len(codes) - .5, -.5), yticks=[])
    forest.xaxis.set_major_locator(MaxNLocator(nbins=4))
    available = False
    for i, code in enumerate(codes):
        color = COLORS[code]
        y = 1.98 + (i + .5) * 1.60 / len(codes)
        _label(fig, .594, y, _name(code), 12, color, True)
        for j, scale in enumerate((old, new)):
            fit = scale["fits"][code]
            value = f"v1.{j}   {fit['status'].capitalize()}"
            if fit["d_eff"] is not None:
                available = True
                lo, mid, hi = (fit[k] for k in ("ci95_low", "d_eff", "ci95_high"))
                level = i + (j - .5) * .25 * len(codes) / 1.60
                forest.hlines(level, lo, hi, color=color, lw=1.7)
                forest.plot(mid, level, "o", color=color, ms=7, mew=1.5, mfc=color if j else "white")
                value = f"{mid:.2f}   [{lo:.2f}, {hi:.2f}]"
            _label(fig, .969, y + (j - .5) * .25, value, 11.2, INK if j else MUTED, j, "right")
    if not available:
        forest.set_visible(False)

    _label(fig, .594, 4.29, "Finite-size crossings", 15, INK, True)
    _label(fig, .594, 4.67, "Code pair", 11, MUTED, True)
    for x, version in zip((.75, .901), VERSIONS):
        _label(fig, x, 4.67, version, 11, MUTED, True, "center")
    pairs = list(zip(old["crossings"], new["crossings"], strict=True))
    for i, (a, b) in enumerate(pairs):
        y = 5.06 + i * .39
        _label(fig, .594, y, " / ".join(code.split("_")[1] for code in a["codes"]), 12, INK, True)
        for x, c in zip((.75, .901), (a, b)):
            label = c["status"].capitalize() if c["p"] is None else f"{c['p']:.3%}"
            if c["status"] == "uncertain":
                label += " †"
            _label(fig, x, y, label, 11.6, INK, align="center")
    if not pairs:
        _label(fig, .594, 5.06, "At least two codes are needed.")
    if any(c["status"] == "uncertain" for pair in pairs for c in pair):
        _label(fig, .594, 6.29, "† Wilson intervals overlap at one or both ends of the bracket.", 10.6)
    _label(fig, .025, 6.96, "Shading marks the fit range. Whiskers show v1.1 Wilson 95% intervals. "
           "Triangles mark upper bounds at zero failures. Crossings apply only to the sampled code sizes.", 10.6)
    fig.savefig(path, dpi=160)


def plot_crossings(report: dict, path: Path) -> None:
    """Use a shared linear scale for the independent dense crossing grid."""
    cases = report["cells"]
    codes = [code for code in COLORS if any(c["code"] == code for c in cases)]
    rates = sorted({c["p"] for c in cases})
    fig = Figure(figsize=(15.5, 6.25), facecolor="white")
    _heading(fig, "Independent check of finite-size crossings", cases, report["rounds"])
    handles = [Line2D([], [], color=COLORS[code], lw=3, label=_name(code)) for code in codes]
    fig.legend(handles=handles, ncols=len(codes), loc="center right", bbox_to_anchor=(.98, .91),
               frameon=False, labelcolor=INK, fontsize=12)
    axes = []
    for j, method in enumerate(METHODS):
        x = .075 + .48 * j
        _label(fig, x, 1.30, VERSIONS[j], 14, INK, True)
        ax = _panel(fig, x, 1.65, .408, 3.21)
        axes.append(ax)
        for marker, code in zip(("o", "s", "^", "D"), codes):
            cells = sorted((c for c in cases if c["code"] == code), key=lambda c: c["p"])
            points = [(c["decoders"][method]["failures"], c["shots"]) for c in cells]
            y = np.array([k / n for k, n in points])
            lo, hi = np.array([wilson_ci95(k, n) for k, n in points]).T
            ax.errorbar([c["p"] for c in cells], y, yerr=np.maximum(0., [y - lo, hi - y]),
                        color=COLORS[code], marker=marker, lw=2, ms=6, elinewidth=1, capsize=3)
        ax.set_xticks(rates, [_rate(p) for p in rates])
        ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
        ax.set_xlabel("Physical error rate  p", color=INK, fontsize=12, labelpad=10)
        ax.grid(axis="y", color=GRID, lw=.85)
    axes[0].set_ylabel("Block logical error rate", color=INK, fontsize=12, labelpad=9)
    upper = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, upper)
    _label(fig, .025, 5.94, "Whiskers show pointwise 95% Wilson intervals. "
           "Lines connect measured rates. Crossings describe these code sizes and round count only.", 11)
    fig.savefig(path, dpi=160)


def plot_study(report: dict, directory: Path) -> None:
    """Regenerate the archived figures for either grid."""
    if "fit_sensitivity" in report:
        plot_report(report, directory / "scaling.png")
        plot_performance(report, directory / "comparison.png")
    else:
        plot_crossings(report, directory / "comparison.png")


def _performance_rows(report):
    """Keep the single-rate control and pool timings with the same shot weights as LER."""
    def summary(label, group, cells):
        shots = [c["shots"] for c in cells]
        if sum(shots) != group["shots"]:
            raise ValueError("Pooled shot count disagrees with the measured settings")
        times = [[c["decoders"][m]["us_per_shot"] for m in METHODS] for c in cells]
        return label, group, np.average(times, weights=shots, axis=0)

    cells = report["cells"]
    if not cells:
        raise ValueError("No performance measurements")
    for code in sorted(report["by_code"], key=lambda k: int(k.split("_")[1])):
        cases = sorted((c for c in cells if c["code"] == code), key=lambda c: c["p"])
        if len(cases) > 1:
            yield summary(_name(code), report["by_code"][code], cases)
        for case in cases:
            yield summary(_name(code) if len(cases) == 1 else "", case, [case])
    yield summary("Overall", report["pooled"], cells)


def plot_performance(report: dict, path: Path) -> None:
    """Show pointwise paired changes alongside the underlying counts and timings."""
    rows = list(_performance_rows(report))
    effects = [s["effects"]["memory"] for _, s, _ in rows]
    limit = max(abs(e[k]) for e in effects for k in ("ci95_low", "ci95_high")) * 110 or .01
    changes = [b / a - 1 for _, _, (a, b) in rows]
    time_limit = max(.05, max(map(abs, changes)) * 1.12)
    top, row = 1.98, .353
    body = len(rows) * row
    height = top + body + 1.12
    fig = Figure(figsize=(15.5, height), facecolor="white")
    _heading(fig, "Paired decoding outcomes by physical error rate", report["cells"], report["rounds"])
    _label(fig, .977, .53, "    →    ".join(VERSIONS), 13, INK, True, "right")
    _band(fig, .012, 1.08, .976, top - 1.08, INK)
    for x, title, unit, align in (
        (.022, "Code", "", "left"), (.133, "Rate", "p", "right"),
        (.207, "Shots", "Paired", "right"), (.331, "Block failures", "v1.0 → v1.1", "right"),
        (.453, "Rescued / new", "vs v1.0", "right"),
        (.476, "Change in block LER", "Paired 95% interval", "left"),
        (.704, "Δ LER", "pp", "right"), (.842, "µs per shot", "v1.0 → v1.1", "right"),
        (.859, "Time change", "Relative to v1.0", "left"),
    ):
        _label(fig, x, 1.37, title, 12, "white", True, align)
        _label(fig, x, 1.71, unit, 10.7, "#DDE7F2", align=align)

    forest = _panel(fig, .476, top, .157, body)
    timing = _panel(fig, .858, top, .069, body)
    for ax, bound, ticks in ((forest, limit, 4), (timing, time_limit, 3)):
        ax.set(ylim=(len(rows) - .5, -.5), yticks=[], xlim=(-bound, bound))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks, symmetric=True))
        ax.axvline(0, color=MUTED, lw=1.1)
        ax.tick_params(labelsize=10)
    timing.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    for i, ((name, stats, (a, b)), e, change) in enumerate(zip(rows, effects, changes)):
        y = top + (i + .5) * row
        bold = bool(name)
        if bold or i % 2:
            _band(fig, .012, y - row / 2, .976, row, "#DFECF5" if bold else "#F4F7FA")
        before, after = (stats["decoders"][m]["failures"] for m in METHODS)
        sparse = min(before, after) < 10
        rate = _rate(stats["p"]) if "p" in stats else "All"
        shift = f"{100 * e['delta']:+.3f}".replace("-", "−") if e["delta"] else "0.000"
        _label(fig, .022, y, name, 11.6, INK, True)
        for x, s in (
            (.133, rate), (.207, f"{stats['shots']:,}"),
            (.331, f"{before:,} → {after:,}" + (" †" if sparse else "")),
            (.453, f"{e['control_only']:,} / {e['treatment_only']:,}"),
            (.704, shift), (.842, f"{a:,.1f} → {b:,.1f}"),
        ):
            _label(fig, x, y, s, 11.2, INK, bold, "right")
        forest.hlines(i, 100 * e["ci95_low"], 100 * e["ci95_high"], color=INK, lw=1.6)
        forest.plot(100 * e["delta"], i, "D" if bold else "o", ms=6, color=INK,
                    mec=INK if sparse else "white", mfc="white" if sparse else INK)
        color = "#007B6B" if change <= 0 else "#AC4C1A"
        timing.barh(i, change, color=color, height=.58)
        time_delta = f"{change:+.1%}".replace("-", "−") if abs(change) >= .0005 else "0.0%"
        _label(fig, .979, y, time_delta, 11.4, color, bold, "right")
    _label(fig, .022, height - .52, "† Fewer than 10 failures in at least one version. "
           "Rescued and new count failures unique to v1.0 and v1.1, respectively. Intervals are pointwise.", 11)
    _label(fig, .022, height - .22, "Negative changes favor v1.1. LER differences use percentage points (pp). "
           "Pooled times weight each setting’s median by its shot count.", 11)
    fig.savefig(path, dpi=160)
