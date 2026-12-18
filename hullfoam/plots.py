"""Static figures (matplotlib, PNG) for the hull previews and the comparison report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Reference palette (validated categorical order; light chart surface).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D"]       # composite encoding past 8 series
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
WAVE_CMAP = LinearSegmentedColormap.from_list(
    "wave", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2aaa9", "#e34948", "#9e2323"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9.5,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "legend.frameon": False, "legend.labelcolor": INK_2,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def series_style(i: int) -> dict:
    return dict(color=SERIES[i % len(SERIES)], marker=MARKERS[(i // len(SERIES)) % len(MARKERS)],
                markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.6)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Hull preview
# --------------------------------------------------------------------------------------

def hull_preview(placed, path: Path, title: str = "") -> Path:
    """Profile, plan and body views of the hull as placed in the CFD frame."""
    tris = placed.tris
    h = placed.hydro
    wet = tris[:, :, 2].mean(axis=1) < 0

    # Size rows to the hull's proportions so the equal-aspect views fill their panels.
    ext = np.ptp(tris.reshape(-1, 3), axis=0)
    left_w = 7.6
    rows = [max(left_w * ext[2] / ext[0], 0.9), max(left_w * ext[1] / ext[0], 0.9)]
    fig = plt.figure(figsize=(11, sum(rows) + 2.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], height_ratios=rows, wspace=0.15, hspace=0.6,
                          top=0.80, bottom=0.12)
    views = [
        (fig.add_subplot(gs[0, 0]), (0, 2), "Profile (x-z)", "x [m]", "z [m]"),
        (fig.add_subplot(gs[1, 0]), (0, 1), "Plan (x-y)", "x [m]", "y [m]"),
        (fig.add_subplot(gs[:, 1]), (1, 2), "Body (y-z)", "y [m]", "z [m]"),
    ]
    for ax, (i, j), name, xl, yl in views:
        ax.grid(False)
        for mask, face in ((~wet, "#d9d8d2"), (wet, "#9ec5f4")):
            if mask.any():
                ax.add_collection(PolyCollection(tris[mask][:, :, [i, j]], facecolors=face,
                                                 edgecolors="none", alpha=0.6))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if j == 2:
            ax.axhline(0.0, color=INK_2, lw=1.0)
            ax.annotate("waterline", (ax.get_xlim()[0], 0), xytext=(4, 4), textcoords="offset points",
                        color=INK_2, fontsize=8)
    prof = views[0][0]
    prof.plot([h.lcb], [h.vcb], marker="o", ms=7, color=INK, mec=SURFACE, mew=1.6, ls="none")
    prof.annotate("B", (h.lcb, h.vcb), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK)
    if h.lcg is not None:
        prof.plot([h.lcg], [h.vcg], marker="X", ms=8, color=INK, mec=SURFACE, mew=1.2, ls="none")
        prof.annotate("G", (h.lcg, h.vcg), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    prof.annotate("bow →", (prof.get_xlim()[1], prof.get_ylim()[1]), xytext=(-40, -12),
                  textcoords="offset points", fontsize=8.5, color=INK_2)

    txt = (f"mass {h.mass:.3g} kg   draft {h.draft * 1e3:.1f} mm   trim {h.trim_deg:+.2f}°   "
           f"Lwl {h.lwl:.3f} m   Bwl {h.bwl:.3f} m   S {h.wetted_area:.4f} m²   "
           f"Cb {h.cb:.3f}   Cp {h.cp:.3f}")
    fig.suptitle(f"{title} — hull placed for CFD" if title else "Hull placed for CFD",
                 x=0.07, y=0.97, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.07, 0.885, txt, fontsize=9, color=INK_2)
    return _save(fig, Path(path))


# --------------------------------------------------------------------------------------
# Comparison charts
# --------------------------------------------------------------------------------------

def _by_hull(results):
    out = {}
    for r in results:
        out.setdefault(r.hull, []).append(r)
    return {k: sorted(v, key=lambda r: r.speed) for k, v in out.items()}


def line_chart(results, hull_order, x_attr, y_attr, *, title, xlabel, ylabel, path, scale=1.0,
               subtitle=None):
    groups = _by_hull(results)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    handles = []
    direct = len(groups) <= 4
    for i, name in enumerate(hull_order):
        rs = groups.get(name)
        if not rs:
            continue
        x = [getattr(r, x_attr) for r in rs]
        y = [(y_attr(r) if callable(y_attr) else getattr(r, y_attr)) * scale for r in rs]
        st = series_style(i)
        ax.plot(x, y, **st, label=name)
        # Unconverged points: hollow markers so the caveat is visible.
        bad = [k for k, r in enumerate(rs) if not r.converged]
        if bad:
            ax.plot([x[k] for k in bad], [y[k] for k in bad], ls="none", marker=st["marker"],
                    ms=7, mfc=SURFACE, mec=st["color"], mew=1.8)
        if direct:
            ax.annotate(name, (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK_2)
        handles.append(Line2D([], [], **st, label=name))
    ax.set_title(title, pad=18 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    if len(handles) >= 2:
        if any(not r.converged for r in results):
            handles.append(Line2D([], [], ls="none", marker="o", ms=7, mfc=SURFACE, mec=MUTED, mew=1.8,
                                  label="not converged"))
        ax.legend(handles=handles, loc="upper left", fontsize=8.5)
    if direct:
        ax.margins(x=0.12)
    return _save(fig, Path(path))


def convergence_chart(hull, cases, window, path):
    """R_T history per speed for one hull. `cases` = [(speed, iterations, rt_series), ...]."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    n = len(cases)
    ramp = BLUE_RAMP if n <= len(BLUE_RAMP) else [plt.cm.Blues(v) for v in np.linspace(0.4, 0.95, n)]
    for k, (speed, it, rt) in enumerate(cases):
        c = ramp[2] if n == 1 else ramp[int(round(k * (len(ramp) - 1) / (n - 1)))]
        ax.plot(it, rt, color=c, lw=1.4, label=f"{speed:.2f} m/s")
        w = min(window, len(rt))
        ax.axvspan(it[-w], it[-1], color=c, alpha=0.08, lw=0)
    ax.set_title(f"{hull} — resistance convergence", pad=18)
    ax.text(0, 1.015, "shaded: averaging window", transform=ax.transAxes, fontsize=8.5, color=MUTED,
            va="bottom")
    ax.set_xlabel("iteration (local time stepping)")
    ax.set_ylabel("R_T [N]")
    finals = [rt[-min(window, len(rt)):] for _, _, rt in cases]
    if finals:
        hi = max(float(np.max(f)) for f in finals)
        ax.set_ylim(0, 1.8 * hi)
    if n >= 2:
        ax.legend(loc="upper right", fontsize=8.5, ncol=min(n, 3))
    return _save(fig, Path(path))


def wave_patterns(hull, entries, hull_tris, path):
    """Free-surface elevation maps. entries = [(speed, fn, points (N,3)), ...]."""
    wl = None
    L = 1.0
    if hull_tris is not None:
        from .geometry import clip
        L = float(np.ptp(hull_tris[:, :, 0]))
        sub = clip(hull_tris, (0, 0, 1), 0.0).reshape(-1, 3)
        wl = sub[np.abs(sub[:, 2]) < 1e-9]          # waterline crossings of the hull
    xlim, ylim = (-1.6 * L, 1.35 * L), (-0.8 * L, 0.8 * L)
    aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    n = len(entries)
    fig, axes = plt.subplots(n, 1, figsize=(9.5, 9.5 / aspect * n + 0.6), squeeze=False)
    for ax, (speed, fn, pts) in zip(axes[:, 0], entries):
        ax.grid(False)
        keep = (pts[:, 0] > xlim[0] - 0.1 * L) & (pts[:, 0] < xlim[1] + 0.1 * L) & (pts[:, 1] > ylim[0] - 0.1 * L)
        pts = pts[keep]
        x = np.concatenate([pts[:, 0], pts[:, 0]])
        y = np.concatenate([pts[:, 1], -pts[:, 1]])
        z = np.concatenate([pts[:, 2], pts[:, 2]]) * 1000.0
        lim = float(np.percentile(np.abs(z), 99.5)) or 1e-3
        tc = ax.tricontourf(x, y, z, levels=np.linspace(-lim, lim, 25), cmap=WAVE_CMAP, extend="both")
        if wl is not None and len(wl):
            ax.fill(*_outline(wl), color="#d9d8d2", ec=INK_2, lw=0.8, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(f"{speed:.2f} m/s  (Fn {fn:.2f})", fontsize=10)
        ax.set_ylabel("y [m]")
        cb = fig.colorbar(tc, ax=ax, fraction=0.03, pad=0.015)
        cb.set_label("elevation [mm]", color=INK_2)
        cb.outline.set_visible(False)
    axes[-1, 0].set_xlabel("x [m]  (flow from right to left)")
    fig.suptitle(f"{hull} — free-surface elevation (red = crest, blue = trough)",
                 x=0.07, ha="left", fontsize=12, fontweight="bold")
    return _save(fig, Path(path))


def _outline(pts):
    """Closed outline of a symmetric waterplane from its boundary points."""
    x, y = pts[:, 0], np.abs(pts[:, 1])
    bins = np.linspace(x.min(), x.max(), 120)
    idx = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
    xs, ys = [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            xs.append(x[m].mean())
            ys.append(y[m].max())
    xs, ys = np.array(xs), np.array(ys)
    return np.concatenate([xs, xs[::-1]]), np.concatenate([ys, -ys[::-1]])
