import math

import numpy as np
import pytest

from hullfoam import geometry as g
from hullfoam.stlio import read_stl, write_stl


def box(lx, ly, lz):
    """Closed, outward-oriented box mesh with corner at the origin."""
    v = np.array([[x, y, z] for z in (0, lz) for y in (0, ly) for x in (0, lx)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = []
    for a, b, c, d in quads:
        tris += [(a, b, c), (a, c, d)]
    return v[np.array(tris)]


def sphere(r, n=48):
    th = np.linspace(0, math.pi, n + 1)
    ph = np.linspace(0, 2 * math.pi, 2 * n + 1)
    p = lambda i, j: (r * math.sin(th[i]) * math.cos(ph[j]), r * math.sin(th[i]) * math.sin(ph[j]), r * math.cos(th[i]))
    tris = []
    for i in range(n):
        for j in range(2 * n):
            a, b, c, d = p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)
            if i > 0:
                tris.append((a, b, d))
            if i < n - 1:
                tris.append((b, c, d))
    return np.array(tris, float)


def test_box_hydrostatics():
    t, chk = g.check_and_fix(box(2.0, 0.5, 0.4))
    assert chk.watertight and not chk.flipped
    h = g.hydrostatics_at(t, 0.1, mass=1.0, rho=1.0)
    assert h.volume == pytest.approx(2.0 * 0.5 * 0.1)
    assert h.wetted_area == pytest.approx(2.0 * 0.5 + 2 * (2.0 * 0.1) + 2 * (0.5 * 0.1))
    assert h.waterplane_area == pytest.approx(1.0)
    assert h.lcb == pytest.approx(1.0)
    assert h.vcb == pytest.approx(-0.05)
    assert h.lwl == pytest.approx(2.0) and h.bwl == pytest.approx(0.5)
    assert h.cb == pytest.approx(1.0) and h.cp == pytest.approx(1.0, rel=1e-3)


def test_flipped_normals_are_fixed():
    t, chk = g.check_and_fix(box(1, 1, 1)[:, [0, 2, 1]])
    assert chk.flipped
    assert g.submerged_volume(t, 0.5) == pytest.approx(0.5)


def test_open_surface_detected():
    _, chk = g.check_and_fix(box(1, 1, 1)[:-2])
    assert not chk.watertight and chk.open_edges == 4


def test_sphere_half_submerged():
    r = 0.3
    t, chk = g.check_and_fix(sphere(r))
    assert chk.watertight
    h = g.hydrostatics_at(t, 0.0, mass=1.0, rho=1.0)
    assert h.volume == pytest.approx(2 / 3 * math.pi * r ** 3, rel=2e-3)
    assert h.wetted_area == pytest.approx(2 * math.pi * r ** 2, rel=2e-3)
    assert h.vcb == pytest.approx(-3 * r / 8, rel=5e-3)
    assert h.max_section_area == pytest.approx(math.pi * r ** 2 / 2, rel=5e-3)


def test_solve_waterline_box():
    t, _ = g.check_and_fix(box(2.0, 0.5, 0.4))
    assert g.solve_waterline(t, 0.15) == pytest.approx(0.15, abs=1e-9)
    with pytest.raises(ValueError, match="sink"):
        g.solve_waterline(t, 1.0)


def test_orientation_fusion_y_up_mm():
    # Box modelled in mm with y up and length along -z (bow toward -z).
    t = box(500.0, 400.0, 2000.0) - np.array([250.0, 0.0, 2000.0])
    o = g.orient(t, "mm", up="+y", forward="-z")
    ext = np.ptp(o.reshape(-1, 3), axis=0)
    assert ext == pytest.approx([2.0, 0.5, 0.4])
    _, chk = g.check_and_fix(o)
    assert not chk.flipped  # proper rotation keeps outward normals


def test_place_hull_draft_from_mass():
    t = box(1000.0, 200.0, 100.0)  # mm, z up, bow +x
    ph = g.place_hull(t, units="mm", up="+z", forward="+x", mass=6.0, rho=1000.0)
    assert ph.hydro.draft == pytest.approx(0.03, rel=1e-6)
    assert ph.tris[:, :, 2].min() == pytest.approx(-0.03)
    assert ph.tris[:, :, 0].min() == pytest.approx(0.0)
    assert abs(ph.tris[:, :, 1].min() + ph.tris[:, :, 1].max()) < 1e-12
    assert ph.symmetry_error < 1e-9


def test_place_hull_trim_to_lcg():
    # Wedge-free test: a box trimmed to an LCG aft of centre must trim by the stern.
    t = box(1.0, 0.2, 0.1)
    ph = g.place_hull(t, units="m", up="+z", forward="+x", mass=6.0, rho=1000.0, lcg=0.45)
    assert ph.hydro.trim_deg < 0
    assert ph.hydro.lcb == pytest.approx(ph.hydro.lcg, abs=1e-5)
    assert ph.hydro.volume == pytest.approx(0.006, rel=1e-6)


def test_stl_roundtrip(tmp_path):
    t = sphere(1.0, 8)
    for binary in (True, False):
        p = tmp_path / f"s_{binary}.stl"
        write_stl(p, t, binary=binary)
        assert np.allclose(read_stl(p), t, atol=1e-5)


def test_inconsistent_orientation_detected():
    t = box(1, 1, 1)
    t[:4] = t[:4][:, [0, 2, 1]]
    _, chk = g.check_and_fix(t)
    assert chk.watertight and not chk.consistent
    with pytest.raises(ValueError, match="inconsistent"):
        g.place_hull(t, units="m", up="+z", forward="+x", mass=100.0, rho=1000.0)
