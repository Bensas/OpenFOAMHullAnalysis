"""Parsing of OpenFOAM postProcessing output and convergence assessment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def _time_dirs(root: Path) -> list[Path]:
    dirs = []
    for d in root.iterdir() if root.is_dir() else []:
        try:
            dirs.append((float(d.name), d))
        except ValueError:
            pass
    return [d for _, d in sorted(dirs)]


def read_forces(case: Path) -> dict[str, np.ndarray] | None:
    """Read postProcessing/forces/*/force.dat into column arrays (restarts concatenated).

    Returns columns: time, total_x/y/z, pressure_x/y/z, viscous_x/y/z (half-model values).
    """
    root = Path(case) / "postProcessing" / "forces"
    rows, names = [], None
    for d in _time_dirs(root):
        f = d / "force.dat"
        if not f.exists():
            continue
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("#"):
                cols = line[1:].split()
                if cols and cols[0].lower() == "time" and "total_x" in cols:
                    names = cols
                continue
            parts = line.replace("(", " ").replace(")", " ").split()
            if names and len(parts) == len(names):
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    pass  # partially written line
    if not rows or names is None:
        return None
    arr = np.array(rows)
    # Keep the last value written for each time (restarts may overlap).
    _, idx = np.unique(arr[:, 0][::-1], return_index=True)
    arr = arr[::-1][idx]
    out = {n.lower(): arr[:, i] for i, n in enumerate(names)}
    out["time"] = out.pop(names[0].lower())
    return out


@dataclass
class WindowStats:
    n_iter: int
    window: int
    mean: float
    rel_std: float
    rel_drift: float   # |linear trend over the window| / mean
    converged: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _rel_std_drift(w: np.ndarray) -> tuple[float, float, float]:
    mean = float(w.mean())
    slope = np.polyfit(np.arange(len(w), dtype=float), w, 1)[0]
    return mean, float(w.std() / abs(mean)), float(abs(slope * len(w)) / abs(mean))


def window_stats(series: np.ndarray, window: int, tol: float) -> WindowStats | None:
    """Statistics of the last `window` samples.

    Converged means: relative std and relative linear drift below `tol` both for the last
    window and for the window ending window/2 samples earlier. Requiring the criterion to
    hold over 1.5 windows avoids stopping at a momentary turning point of a slow oscillation.
    """
    n = len(series)
    if n < max(window, 10):
        return None
    if float(series[-window:].mean()) == 0.0:
        return None
    mean, rel_std, rel_drift = _rel_std_drift(series[-window:])
    converged = rel_std < tol and rel_drift < tol
    lag = window // 2
    if n >= window + lag:
        _, s2, d2 = _rel_std_drift(series[-window - lag:-lag])
        converged = converged and s2 < tol and d2 < tol
    else:
        converged = False
    return WindowStats(n, window, mean, rel_std, rel_drift, converged)


def read_yplus(case: Path) -> dict | None:
    """Latest yPlus statistics for the hull patch: {'min', 'max', 'average'}."""
    root = Path(case) / "postProcessing" / "yPlus"
    last = None
    for d in _time_dirs(root):
        f = d / "yPlus.dat"
        if not f.exists():
            continue
        for line in f.read_text(errors="replace").splitlines():
            parts = line.split()
            if not line.startswith("#") and len(parts) >= 5 and parts[1] == "hull":
                try:
                    last = {"min": float(parts[2]), "max": float(parts[3]), "average": float(parts[4])}
                except ValueError:
                    pass
    return last


def latest_free_surface(case: Path) -> np.ndarray | None:
    """Points (x, y, z) of the alpha.water = 0.5 iso-surface at the latest write time."""
    root = Path(case) / "postProcessing" / "freeSurface"
    for d in reversed(_time_dirs(root)):
        files = sorted(d.glob("*.raw"))
        if not files:
            continue
        pts = []
        for line in files[0].read_text(errors="replace").splitlines():
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    pass
        if pts:
            return np.array(pts)
    return None
