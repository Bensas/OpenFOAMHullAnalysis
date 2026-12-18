"""Parametric computational domain and mesh layout, scaled to the hull.

Strategy (after OpenFOAM's DTCHull tutorial):
  * blockMesh background, stacked in z: fine, uniform cells through a band around the
    free surface over the whole domain, graded coarser towards the bottom and the top;
  * nested boxes around the hull refined only in x and y (topoSet + refineMesh), so cells
    become roughly cubic near the hull while staying flat far away;
  * optionally, a thin shell of cells around the hull surface refined once more in all
    three directions (topoSet surfaceToCell + refineMesh);
  * snappyHexMesh snaps to the hull surface and adds layers. It does no refinement of its
    own: its octree refiner cannot split cells produced by refineMesh's anisotropic cuts.

Hull frame: bow +x, aft end x = 0, centreline y = 0 (half domain y <= 0), waterline z = 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .geometry import G, Hydrostatics

# Sizes are fractions of the overall length L (LOA).
PRESETS = {
    # setup check only (friction ~25% low: boundary layer under-resolved), ~0.1M cells
    "coarse": dict(base_div=5, levels=4, shell_levels=0, layers=2,
                   dz_fs=1 / 200, dz_mid=1 / 100, dz_air=1 / 70),
    # default for hull comparisons, ~0.4-0.8M cells
    "medium": dict(base_div=6, levels=5, shell_levels=1, layers=3,
                   dz_fs=1 / 300, dz_mid=1 / 150, dz_air=1 / 100),
    # verification of the medium results, ~2-4M cells
    "fine":   dict(base_div=6, levels=6, shell_levels=1, layers=3,
                   dz_fs=1 / 450, dz_mid=1 / 220, dz_air=1 / 150),
}

DOMAIN = dict(
    upstream=1.5,    # inlet distance ahead of the bow, in L
    downstream=3.5,  # outlet distance behind the stern
    side=2.0,        # half-width
    depth=1.5,       # water depth below the waterline
    air=0.5,         # height above the waterline (at least freeboard + 0.25 L)
)

# Refinement box margins around the hull (in L): outermost box -> innermost box.
BOX_OUTER = dict(aft=1.5, fwd=0.6, side=0.9, below=0.35, above=0.30)
BOX_INNER = dict(aft=0.15, fwd=0.08, side=0.05, below=0.05, above=0.03)


@dataclass
class ZSegment:
    z0: float
    z1: float
    n: int
    grading: float  # last cell / first cell (blockMesh simpleGrading)

    def cell_centres(self) -> np.ndarray:
        if self.n == 1 or abs(self.grading - 1.0) < 1e-12:
            sizes = np.full(self.n, (self.z1 - self.z0) / self.n)
        else:
            q = self.grading ** (1.0 / (self.n - 1))
            sizes = q ** np.arange(self.n)
            sizes *= (self.z1 - self.z0) / sizes.sum()
        edges = self.z0 + np.concatenate([[0.0], np.cumsum(sizes)])
        return 0.5 * (edges[:-1] + edges[1:])


@dataclass
class MeshDesign:
    preset: str
    params: dict
    L: float
    x0: float
    x1: float
    y0: float
    nx: int
    ny: int
    zsegs: list[ZSegment]
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]]
    shells: list[float]          # nearDistance of each all-direction refinement shell
    layers: int
    location_in_mesh: tuple[float, float, float]
    band: tuple[float, float]
    est_cells_before_snappy: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def z0(self) -> float:
        return self.zsegs[0].z0

    @property
    def z1(self) -> float:
        return self.zsegs[-1].z1

    def to_dict(self) -> dict:
        d = asdict(self)
        d["zsegs"] = [asdict(s) for s in self.zsegs]
        return d


def _graded_segment(z0: float, z1: float, size_at_z0: float, size_at_z1: float) -> ZSegment:
    """Geometric grading between two end cell sizes over [z0, z1]."""
    length = z1 - z0
    a, b = size_at_z0, size_at_z1
    if abs(a - b) / max(a, b) < 1e-6:
        mean = a
    else:
        mean = (a - b) / math.log(a / b)
    n = max(1, int(math.ceil(length / mean)))
    return ZSegment(z0, z1, n, b / a if n > 1 else 1.0)


def _uniform_segment(z0: float, z1: float, size: float) -> ZSegment:
    return ZSegment(z0, z1, max(1, int(math.ceil((z1 - z0) / size - 1e-9))), 1.0)


def design_mesh(hydro: Hydrostatics, speeds: list[float], preset: str = "medium",
                overrides: dict | None = None) -> MeshDesign:
    if preset not in PRESETS:
        raise ValueError(f"unknown mesh preset '{preset}', expected one of {list(PRESETS)}")
    p = {**PRESETS[preset], **(overrides or {})}
    unknown = set(p) - set(PRESETS["medium"])
    if unknown:
        raise ValueError(f"unknown mesh override(s) {sorted(unknown)}; allowed: {sorted(PRESETS['medium'])}")

    L = hydro.loa
    half_b = 0.5 * hydro.boa
    T = hydro.draft
    F = hydro.freeboard
    vmax = max(speeds)
    notes = []

    # Free-surface band: sized from the stagnation head of the fastest speed.
    head = vmax ** 2 / (2 * G)
    h_up = min(max(0.6 * head, 0.02 * L), 0.10 * L)
    h_dn = min(max(0.4 * head, 0.015 * L), 0.07 * L)

    d0 = L / p["base_div"]
    x0 = -DOMAIN["downstream"] * L
    x1 = L + DOMAIN["upstream"] * L
    y0 = -DOMAIN["side"] * L
    nx = int(math.ceil((x1 - x0) / d0))
    ny = int(math.ceil(-y0 / d0))

    depth = DOMAIN["depth"] * L
    top = max(DOMAIN["air"] * L, F + 0.25 * L)
    z_hull = -(T + 0.15 * L)            # bottom of the "hull" layer
    z_air = h_up + 0.12 * L             # top of the near-surface air layer
    dz_fs, dz_mid, dz_air = p["dz_fs"] * L, p["dz_mid"] * L, p["dz_air"] * L

    zsegs = [
        _graded_segment(-depth, z_hull, d0, dz_mid),
        _uniform_segment(z_hull, -h_dn, dz_mid),
        _uniform_segment(-h_dn, 0.0, dz_fs),
        _uniform_segment(0.0, h_up, dz_fs),
        _uniform_segment(h_up, z_air, dz_air),
        _graded_segment(z_air, top, dz_air, d0),
    ]

    # Nested refinement boxes (geometric interpolation of margins, outer -> inner).
    n = p["levels"]
    boxes = []
    for i in range(n):
        f = i / (n - 1) if n > 1 else 1.0
        m = {k: BOX_OUTER[k] * (BOX_INNER[k] / BOX_OUTER[k]) ** f for k in BOX_OUTER}
        side_margin = max(m["side"] * L, 0.25 * half_b) if i == n - 1 else m["side"] * L
        lo = (max(x0, -m["aft"] * L), max(y0, -(half_b + side_margin)), max(-depth, -T - m["below"] * L))
        hi = (min(x1, L + m["fwd"] * L), 0.0, min(top, h_up + m["above"] * L))
        boxes.append((lo, hi))

    location = (x0 * 0.4963 + 1e-3 * L, y0 * 0.4567, -0.6123 * depth)

    # Shells: cells within ~2 cell widths of the hull surface get split in x, y and z.
    shells = [2.0 * d0 / 2 ** (n + k) for k in range(int(p["shell_levels"]))]

    design = MeshDesign(
        preset=preset, params=p, L=L, x0=x0, x1=x1, y0=y0, nx=nx, ny=ny, zsegs=zsegs,
        boxes=boxes, shells=shells, layers=int(p["layers"]),
        location_in_mesh=location, band=(-h_dn, h_up), notes=notes,
    )
    design.est_cells_before_snappy = estimate_cells(design, hull_area=hydro.wetted_area + 2 * hydro.loa * F)
    xy_final = d0 / 2 ** n
    if xy_final > 1.5 * dz_fs * 2:
        notes.append("near-hull cells are much wider than tall; consider a finer preset")
    lam_min = 2 * math.pi * min(speeds) ** 2 / G
    if lam_min < 8 * xy_final:
        notes.append(
            f"lowest speed's wavelength ({lam_min * 1000:.0f} mm) is under 8 near-hull cells; "
            "its wave resistance will be under-resolved (usually small at low Froude number)"
        )
    return design


def estimate_cells(d: MeshDesign, hull_area: float = 0.0) -> int:
    """Approximate cell count after blockMesh + refineMesh (before snappyHexMesh).

    hull_area: full-hull surface area used to estimate the near-surface shells.
    """
    zc = np.concatenate([s.cell_centres() for s in d.zsegs])
    total = float(d.nx * d.ny * len(zc))
    dx0 = (d.x1 - d.x0) / d.nx
    for i, (lo, hi) in enumerate(d.boxes):
        dx = dx0 / 2 ** i   # xy cell size inside box i when it gets refined
        nzi = np.sum((zc > lo[2]) & (zc < hi[2]))
        total += 3.0 * ((hi[0] - lo[0]) / dx) * ((hi[1] - lo[1]) / dx) * nzi
    dz = d.params["dz_mid"] * d.L
    for k, near in enumerate(d.shells):
        dx = dx0 / 2 ** (len(d.boxes) + k)
        cell_vol = dx * dx * dz / 8 ** k
        total += 7.0 * (0.5 * hull_area * 2 * near) / cell_vol   # half domain, shell both sides
    return int(total)
