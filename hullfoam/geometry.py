"""Hull geometry handling: orientation, mesh checks, hydrostatics and floating equilibrium.

All hydrostatic integrals use the divergence theorem on the part of the (closed) hull
surface that lies below the waterplane. Vector fields are chosen so that they vanish on
the cutting planes, so the missing "cap" faces never need to be constructed.

Hull frame used everywhere after `orient()`:  x = forward (bow at +x), y = port, z = up.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048}
G = 9.80665


# --------------------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------------------

def axis_vector(spec: str) -> np.ndarray:
    """Parse an axis spec like '+y', '-z' or 'x' into a unit vector."""
    s = spec.strip().lower()
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    if s not in ("x", "y", "z"):
        raise ValueError(f"invalid axis '{spec}', expected one of +x -x +y -y +z -z")
    v = np.zeros(3)
    v["xyz".index(s)] = sign
    return v


def orientation_matrix(up: str, forward: str) -> np.ndarray:
    """Rotation whose rows are the hull-frame axes (forward, port, up) in model coordinates."""
    ex = axis_vector(forward)
    ez = axis_vector(up)
    if abs(ex @ ez) > 1e-12:
        raise ValueError(f"'up' ({up}) and 'forward' ({forward}) must be perpendicular axes")
    ey = np.cross(ez, ex)
    return np.vstack([ex, ey, ez])


def orient(tris: np.ndarray, units: str, up: str, forward: str) -> np.ndarray:
    """Scale to metres and rotate model coordinates into the hull frame."""
    if units not in UNIT_SCALE:
        raise ValueError(f"unknown units '{units}', expected one of {sorted(UNIT_SCALE)}")
    r = orientation_matrix(up, forward)
    return (tris * UNIT_SCALE[units]) @ r.T


# --------------------------------------------------------------------------------------
# Mesh checks
# --------------------------------------------------------------------------------------

@dataclass
class MeshCheck:
    n_triangles: int
    n_vertices: int
    open_edges: int
    nonmanifold_edges: int
    misoriented_edges: int   # edges whose two triangles disagree on orientation
    degenerate_triangles: int
    flipped: bool

    @property
    def watertight(self) -> bool:
        return self.open_edges == 0 and self.nonmanifold_edges == 0

    @property
    def consistent(self) -> bool:
        return self.misoriented_edges == 0


def _signed_volume(tris: np.ndarray) -> float:
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    zc = tris[:, :, 2].mean(axis=1)
    return float(np.sum(zc * cr[:, 2]) / 2.0)


def check_and_fix(tris: np.ndarray) -> tuple[np.ndarray, MeshCheck]:
    """Drop degenerate triangles, check closure and make normals point outward."""
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    scale = float(np.ptp(tris.reshape(-1, 3), axis=0).max())
    degenerate = area2 <= (1e-12 * scale) ** 2
    tris = tris[~degenerate]

    # Merge coincident vertices to recover connectivity.
    # STL exporters repeat shared vertices bit-for-bit, so a tight weld tolerance suffices
    # and avoids fusing genuinely distinct vertices (e.g. port/starboard near a fine stem).
    tol = 1e-9 * scale
    keys = np.round(tris.reshape(-1, 3) / tol).astype(np.int64)
    _, vid = np.unique(keys, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    collapsed = (vid[:, 0] == vid[:, 1]) | (vid[:, 1] == vid[:, 2]) | (vid[:, 2] == vid[:, 0])
    vid = vid[~collapsed]
    directed = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]])
    edges = np.sort(directed, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    # In a consistently oriented surface each directed edge occurs once (its twin is reversed).
    _, dcounts = np.unique(directed, axis=0, return_counts=True)
    misoriented = int(np.sum(dcounts > 1))

    flipped = False
    if _signed_volume(tris) < 0:
        tris = tris[:, [0, 2, 1]]
        flipped = True

    return tris, MeshCheck(
        n_triangles=len(tris),
        n_vertices=int(vid.max()) + 1 if len(vid) else 0,
        open_edges=int(np.sum(counts == 1)),
        nonmanifold_edges=int(np.sum(counts > 2)),
        misoriented_edges=misoriented,
        degenerate_triangles=int(degenerate.sum()),
        flipped=flipped,
    )


# --------------------------------------------------------------------------------------
# Clipping and integrals
# --------------------------------------------------------------------------------------

def _roll_rows(t: np.ndarray, s: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cyclically roll each triangle so vertex `idx` comes first (keeps orientation)."""
    order = (idx[:, None] + np.arange(3)[None, :]) % 3
    rows = np.arange(len(t))[:, None]
    return t[rows, order], s[rows, order]


def clip(tris: np.ndarray, normal, offset: float) -> np.ndarray:
    """Return the part of the triangle soup lying in the half-space  normal . p <= offset."""
    n = np.asarray(normal, dtype=float)
    s = tris @ n - offset
    below = s <= 0.0
    nb = below.sum(axis=1)
    out = [tris[nb == 3]]

    m1 = nb == 1  # one vertex inside -> one smaller triangle
    if m1.any():
        t, ss = _roll_rows(tris[m1], s[m1], np.argmax(below[m1], axis=1))
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        pab = a + (ss[:, 0] / (ss[:, 0] - ss[:, 1]))[:, None] * (b - a)
        pac = a + (ss[:, 0] / (ss[:, 0] - ss[:, 2]))[:, None] * (c - a)
        out.append(np.stack([a, pab, pac], axis=1))

    m2 = nb == 2  # two vertices inside -> quad split into two triangles
    if m2.any():
        t, ss = _roll_rows(tris[m2], s[m2], np.argmin(below[m2], axis=1))
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        pab = a + (ss[:, 0] / (ss[:, 0] - ss[:, 1]))[:, None] * (b - a)
        pac = a + (ss[:, 0] / (ss[:, 0] - ss[:, 2]))[:, None] * (c - a)
        out.append(np.stack([pab, b, c], axis=1))
        out.append(np.stack([pab, c, pac], axis=1))

    return np.concatenate(out) if out else np.empty((0, 3, 3))


def _quad_sum(v: np.ndarray) -> np.ndarray:
    """12/A * integral of f^2 over a triangle, for a linear f with vertex values v (N, 3)."""
    return (v ** 2).sum(axis=1) + v[:, 0] * v[:, 1] + v[:, 1] * v[:, 2] + v[:, 2] * v[:, 0]


def submerged_volume(tris: np.ndarray, zw: float) -> float:
    sub = clip(tris, (0, 0, 1), zw)
    if len(sub) == 0:
        return 0.0
    cr = np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0])
    return float(np.sum((sub[:, :, 2].mean(axis=1) - zw) * cr[:, 2]) / 2.0)


def submerged_lcb(tris: np.ndarray, zw: float) -> float:
    """Longitudinal centre of buoyancy (x) of the part below z = zw."""
    sub = clip(tris, (0, 0, 1), zw)
    cr = np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0])
    vol = float(np.sum((sub[:, :, 2].mean(axis=1) - zw) * cr[:, 2]) / 2.0)
    mx = float(np.sum(cr[:, 0] / 2.0 * _quad_sum(sub[:, :, 0]) / 12.0))
    return mx / vol


def half_volumes(tris: np.ndarray) -> tuple[float, float]:
    """Volumes of the y<=0 and y>=0 halves (used to check port/starboard symmetry)."""
    out = []
    for sign in (1.0, -1.0):
        part = clip(tris, (0, sign, 0), 0.0)
        cr = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        out.append(abs(float(np.sum(part[:, :, 1].mean(axis=1) * cr[:, 1]) / 2.0)))
    return out[0], out[1]


def section_areas(tris: np.ndarray, zw: float, n_stations: int = 81) -> tuple[np.ndarray, np.ndarray]:
    """Submerged sectional-area curve A(x), from the derivative of the cumulative volume."""
    sub = clip(tris, (0, 0, 1), zw)
    x0, x1 = sub[:, :, 0].min(), sub[:, :, 0].max()
    xs = np.linspace(x0, x1, n_stations)
    h = (x1 - x0) / (4 * (n_stations - 1))

    def vol_aft(xc: float) -> float:
        part = clip(sub, (1, 0, 0), xc)
        if len(part) == 0:
            return 0.0
        cr = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        return float(np.sum((part[:, :, 0].mean(axis=1) - xc) * cr[:, 0]) / 2.0)

    areas = np.array([(vol_aft(x + h) - vol_aft(x - h)) / (2 * h) for x in xs])
    return xs, np.clip(areas, 0.0, None)


def solve_waterline(tris: np.ndarray, volume: float) -> float:
    """z of the waterplane that gives the requested submerged volume (bisection)."""
    zmin, zmax = float(tris[:, :, 2].min()), float(tris[:, :, 2].max())
    vmax = submerged_volume(tris, zmax)
    if volume >= vmax:
        raise ValueError(
            f"requested displacement volume {volume:.6g} m^3 exceeds the hull's total volume "
            f"{vmax:.6g} m^3 - the hull would sink (check mass and units)"
        )
    lo, hi = zmin, zmax
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if submerged_volume(tris, mid) < volume:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10 * (zmax - zmin):
            break
    return 0.5 * (lo + hi)


def rotate_about_y(tris: np.ndarray, theta: float, pivot) -> np.ndarray:
    """Rotate about a y-parallel axis through `pivot`. theta > 0 puts the bow down."""
    c, s = math.cos(theta), math.sin(theta)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    p = np.asarray(pivot, dtype=float)
    return (tris - p) @ r.T + p


# --------------------------------------------------------------------------------------
# Hydrostatics
# --------------------------------------------------------------------------------------

@dataclass
class Hydrostatics:
    mass: float               # kg
    rho: float                # kg/m^3
    volume: float             # displaced volume, m^3
    trim_deg: float           # static trim, + = bow down
    loa: float                # overall length, m
    boa: float                # overall beam, m
    depth: float              # overall height of the model, m
    draft: float              # waterline to lowest point, m
    freeboard: float          # waterline to highest point, m
    lwl: float                # waterline length, m
    bwl: float                # waterline beam, m
    x_wl_aft: float           # aft end of waterline (x, hull frame), m
    x_wl_fwd: float           # forward end of waterline, m
    wetted_area: float        # static wetted surface, m^2
    waterplane_area: float    # m^2
    max_section_area: float   # m^2
    lcb: float                # longitudinal centre of buoyancy, x in hull frame, m
    lcb_from_aft_wl: float    # LCB measured from aft end of waterline, m
    vcb: float                # vertical centre of buoyancy, z (waterline = 0), m
    cb: float                 # block coefficient
    cp: float                 # prismatic coefficient
    cm: float                 # midship (max section) coefficient
    cwp: float                # waterplane coefficient
    slenderness: float        # L / vol^(1/3)
    lcg: float | None = None  # x in hull frame, when trimmed to an LCG
    vcg: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def hydrostatics_at(tris: np.ndarray, zw: float, mass: float, rho: float, trim_deg: float = 0.0) -> Hydrostatics:
    """Hydrostatic properties of `tris` floating with its waterplane at z = zw."""
    sub = clip(tris, (0, 0, 1), zw)
    a, b, c = sub[:, 0], sub[:, 1], sub[:, 2]
    cr = np.cross(b - a, c - a)
    zrel = sub[:, :, 2] - zw

    vol = float(np.sum(zrel.mean(axis=1) * cr[:, 2]) / 2.0)
    mx = float(np.sum(cr[:, 0] / 2.0 * _quad_sum(sub[:, :, 0]) / 12.0))
    mz = float(np.sum(cr[:, 2] / 2.0 * _quad_sum(zrel) / 12.0))
    lcb, vcb = mx / vol, mz / vol

    wetted = float(0.5 * np.linalg.norm(cr, axis=1).sum())
    awp = float(-np.sum(cr[:, 2]) / 2.0)

    scale = float(np.ptp(tris.reshape(-1, 3), axis=0).max())
    on_wl = np.abs(zrel.reshape(-1)) <= 1e-9 * scale
    wl_pts = sub.reshape(-1, 3)[on_wl]
    if len(wl_pts) < 3:
        raise ValueError("waterplane does not intersect the hull")
    x_aft, x_fwd = float(wl_pts[:, 0].min()), float(wl_pts[:, 0].max())
    lwl = x_fwd - x_aft
    bwl = float(np.ptp(wl_pts[:, 1]))

    zmin, zmax = float(tris[:, :, 2].min()), float(tris[:, :, 2].max())
    draft = zw - zmin
    _, areas = section_areas(tris, zw)
    amax = float(areas.max())
    ext = np.ptp(tris.reshape(-1, 3), axis=0)

    return Hydrostatics(
        mass=mass, rho=rho, volume=vol, trim_deg=trim_deg,
        loa=float(ext[0]), boa=float(ext[1]), depth=float(ext[2]),
        draft=draft, freeboard=zmax - zw, lwl=lwl, bwl=bwl,
        x_wl_aft=x_aft, x_wl_fwd=x_fwd,
        wetted_area=wetted, waterplane_area=awp, max_section_area=amax,
        lcb=lcb, lcb_from_aft_wl=lcb - x_aft, vcb=vcb,
        cb=vol / (lwl * bwl * draft), cp=vol / (amax * lwl), cm=amax / (bwl * draft),
        cwp=awp / (lwl * bwl), slenderness=lwl / vol ** (1.0 / 3.0),
    )


@dataclass
class PlacedHull:
    """Hull in the CFD frame: bow +x, aft end at x = 0, centreline y = 0, waterline z = 0."""
    tris: np.ndarray
    hydro: Hydrostatics
    check: MeshCheck
    symmetry_error: float   # relative volume difference between port and starboard halves
    warnings: list


def place_hull(
    tris_model: np.ndarray,
    *,
    units: str,
    up: str,
    forward: str,
    mass: float,
    rho: float,
    lcg: float | None = None,
    vcg: float | None = None,
    max_trim_deg: float = 10.0,
) -> PlacedHull:
    """Orient, check and float a hull at the draft (and optionally trim) for `mass`.

    lcg / vcg are measured in metres from the aft-most point / lowest point of the hull
    (in the as-modelled attitude). If lcg is None the hull floats at the modelled trim.
    """
    warnings: list[str] = []
    tris = orient(tris_model, units, up, forward)
    tris, check = check_and_fix(tris)
    if not check.watertight:
        warnings.append(
            f"surface is not closed: {check.open_edges} open and {check.nonmanifold_edges} "
            "non-manifold edges. Hydrostatics and meshing need a watertight solid."
        )
    if not check.consistent:
        raise ValueError(
            f"triangle orientation is inconsistent ({check.misoriented_edges} edges): some facets point "
            "inward and others outward, so volumes cannot be computed. Re-export the hull as a solid "
            "body, or repair the normals (e.g. MeshLab: 'Re-Orient all faces coherently')."
        )

    # Hull frame origin: aft-most point x = 0, keel z = 0, centreline y = 0.
    lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    tris = tris - np.array([lo[0], 0.5 * (lo[1] + hi[1]), lo[2]])

    v_neg, v_pos = half_volumes(tris)
    sym_err = abs(v_pos - v_neg) / max(v_pos + v_neg, 1e-30) * 2.0
    if sym_err > 0.02:
        warnings.append(
            f"hull is not port/starboard symmetric (half volumes differ by {100 * sym_err:.1f}%); "
            "the half-domain CFD model assumes symmetry"
        )

    volume = mass / rho
    trim = 0.0
    gx = gz = None
    if lcg is not None:
        zw0 = solve_waterline(tris, volume)
        gx = float(lcg)
        gz = float(vcg) if vcg is not None else zw0

        def residual(theta: float) -> float:
            t = rotate_about_y(tris, theta, (gx, 0.0, gz))
            return submerged_lcb(t, solve_waterline(t, volume)) - gx

        lo_t, hi_t = -math.radians(max_trim_deg), math.radians(max_trim_deg)
        r_lo, r_hi = residual(lo_t), residual(hi_t)
        if r_lo * r_hi > 0:
            raise ValueError(
                f"no trim equilibrium within +/-{max_trim_deg} deg for LCG = {lcg} m from the aft end; "
                "check the LCG value and the 'forward' axis"
            )
        for _ in range(40):
            mid = 0.5 * (lo_t + hi_t)
            r_mid = residual(mid)
            if r_lo * r_mid <= 0:
                hi_t = mid
            else:
                lo_t, r_lo = mid, r_mid
            if hi_t - lo_t < 1e-7:
                break
        trim = 0.5 * (lo_t + hi_t)
        tris = rotate_about_y(tris, trim, (gx, 0.0, gz))

    zw = solve_waterline(tris, volume)
    shift = np.array([tris[:, :, 0].min(), 0.0, zw])
    tris = tris - shift
    hydro = hydrostatics_at(tris, 0.0, mass, rho, trim_deg=math.degrees(trim))
    if gx is not None:
        hydro.lcg, hydro.vcg = gx - shift[0], gz - shift[2]

    if hydro.draft < 0.02 * hydro.lwl:
        warnings.append(f"very small draft ({hydro.draft * 1000:.1f} mm): check mass and units")
    if hydro.freeboard < 0.05 * hydro.lwl:
        warnings.append(f"low freeboard ({hydro.freeboard * 1000:.1f} mm): bow waves may overtop the deck")

    return PlacedHull(tris=tris, hydro=hydro, check=check, symmetry_error=sym_err, warnings=warnings)
