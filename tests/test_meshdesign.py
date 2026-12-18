import pytest

from hullfoam.geometry import place_hull
from hullfoam.meshdesign import PRESETS, design_mesh

from test_geometry import box


@pytest.fixture(scope="module")
def hydro():
    return place_hull(box(1000.0, 200.0, 140.0), units="mm", up="+z", forward="+x",
                      mass=5.0, rho=1000.0).hydro


@pytest.mark.parametrize("preset", list(PRESETS))
def test_layout_is_consistent(hydro, preset):
    d = design_mesh(hydro, [0.5, 1.0, 1.5], preset)
    # z blocks are contiguous, positive height, and z = 0 is a block boundary
    for a, b in zip(d.zsegs, d.zsegs[1:]):
        assert a.z1 == pytest.approx(b.z0)
    assert all(s.z1 > s.z0 and s.n >= 1 for s in d.zsegs)
    assert any(abs(s.z1) < 1e-15 for s in d.zsegs)
    # domain encloses the hull with margin
    assert d.x0 < -d.L and d.x1 > 2 * d.L and d.z0 < -hydro.draft and d.z1 > hydro.freeboard
    # boxes nested, inside the domain, and covering the hull
    for (lo, hi), (lo2, hi2) in zip(d.boxes, d.boxes[1:]):
        assert all(l1 <= l2 + 1e-12 for l1, l2 in zip(lo, lo2))
        assert all(h1 >= h2 - 1e-12 for h1, h2 in zip(hi, hi2))
    lo, hi = d.boxes[-1]
    assert lo[0] < 0 and hi[0] > hydro.loa and lo[1] < -hydro.boa / 2 and lo[2] < -hydro.draft
    assert d.boxes[0][0][0] >= d.x0 and d.boxes[0][1][0] <= d.x1
    # seed point is in the fluid, away from the hull
    x, y, z = d.location_in_mesh
    assert d.x0 < x < 0 and d.y0 < y < 0 and d.z0 < z < -hydro.draft
    assert len(d.shells) == PRESETS[preset]["shell_levels"]
    assert d.est_cells_before_snappy > 0


def test_band_grows_with_speed(hydro):
    slow = design_mesh(hydro, [0.5], "medium")
    fast = design_mesh(hydro, [2.0], "medium")
    assert fast.band[1] > slow.band[1] and fast.band[0] < slow.band[0]


def test_unknown_override_rejected(hydro):
    with pytest.raises(ValueError, match="unknown mesh override"):
        design_mesh(hydro, [1.0], "medium", {"levelz": 3})
