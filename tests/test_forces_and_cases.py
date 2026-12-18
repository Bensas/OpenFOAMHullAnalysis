import math
from pathlib import Path

import numpy as np
import pytest

from hullfoam import foamcase
from hullfoam.analysis import compute_result, ittc57_cf
from hullfoam.forces import read_forces, read_yplus, window_stats
from hullfoam.geometry import place_hull
from hullfoam.meshdesign import design_mesh

from test_geometry import box

FORCE_HEADER = (
    "# Force         \n# CofR          : (5.0e-01 0 0)\n#\n"
    "# Time          \ttotal_x total_y total_z\tpressure_x pressure_y pressure_z\tviscous_x viscous_y viscous_z\n"
)


def write_forces(case: Path, start: int, values: np.ndarray, partial_last=False):
    d = case / "postProcessing" / "forces" / str(start)
    d.mkdir(parents=True, exist_ok=True)
    lines = [FORCE_HEADER]
    for i, fx in enumerate(values, start=start + 1):
        lines.append(f"{i}  {fx:.8e} 1.0 2.0 {0.3 * fx:.8e} 1.0 2.0 {0.7 * fx:.8e} 0 0\n")
    text = "".join(lines)
    if partial_last:
        text += f"{start + len(values) + 1}  -1.0e-01 1.0"   # being written
    (d / "force.dat").write_text(text)


def test_read_forces_concatenates_restarts(tmp_path):
    write_forces(tmp_path, 0, np.full(100, -0.2))
    write_forces(tmp_path, 90, np.full(20, -0.3), partial_last=True)  # restart overlaps 91..100
    f = read_forces(tmp_path)
    assert len(f["time"]) == 110
    assert f["time"][0] == 1 and f["time"][-1] == 110
    assert f["total_x"][95] == pytest.approx(-0.3)   # overlap takes the restart's values
    assert f["viscous_x"][0] == pytest.approx(0.7 * -0.2)


def test_read_yplus(tmp_path):
    d = tmp_path / "postProcessing" / "yPlus" / "0"
    d.mkdir(parents=True)
    (d / "yPlus.dat").write_text("# y+ ()\n# Time\tpatch\tmin\tmax\taverage\n"
                                 "250\thull\t0.4\t314.0\t26.1\n500\thull\t0.5\t303.0\t25.3\n")
    assert read_yplus(tmp_path) == {"min": 0.5, "max": 303.0, "average": 25.3}


def test_window_stats_convergence():
    rng = np.random.default_rng(0)
    flat = 1.0 + 0.001 * rng.standard_normal(1000)
    assert window_stats(flat, 200, 0.01).converged
    drifting = np.linspace(1.0, 1.2, 1000)
    s = window_stats(drifting, 200, 0.01)
    assert not s.converged and s.rel_drift > 0.01
    # A slow oscillation caught at a turning point: last window looks flat, but the
    # lagged window does not, so it must not count as converged.
    t = np.arange(1000)
    osc = 1.0 + 0.05 * np.cos(2 * math.pi * (t - 999) / 1600)
    assert not window_stats(osc, 200, 0.01).converged
    assert window_stats(flat[:150], 200, 0.01) is None


def test_ittc57():
    assert ittc57_cf(1e6) == pytest.approx(0.075 / 16.0)


def test_compute_result_doubles_half_model():
    ph = place_hull(box(1000.0, 200.0, 100.0), units="mm", up="+z", forward="+x", mass=6.0, rho=1000.0)
    n = 500
    forces = {
        "time": np.arange(1, n + 1, dtype=float),
        "total_x": np.full(n, -0.5), "pressure_x": np.full(n, -0.2), "viscous_x": np.full(n, -0.3),
        "total_z": np.full(n, 6.0 * 9.80665 / 2),
    }
    r, s = compute_result("box", ph.hydro, 1.0, 1e-6, forces, 200, 0.01, 0.5, None)
    assert r.r_total == pytest.approx(1.0)
    assert r.r_pressure == pytest.approx(0.4) and r.r_viscous == pytest.approx(0.6)
    assert r.lift_over_weight == pytest.approx(1.0)
    assert r.pe == pytest.approx(1.0)
    assert r.ct == pytest.approx(1.0 / (0.5 * 1000.0 * ph.hydro.wetted_area))
    assert r.wh_per_km_electrical == pytest.approx(r.wh_per_km / 0.5)
    assert s.converged


def test_case_writers(tmp_path):
    ph = place_hull(box(1000.0, 200.0, 100.0), units="mm", up="+z", forward="+x", mass=5.0, rho=1000.0)
    d = design_mesh(ph.hydro, [0.5, 1.5], "coarse")
    stl = tmp_path / "hull.stl"
    from hullfoam.stlio import write_stl
    write_stl(stl, ph.tris)
    mesh = tmp_path / "mesh"
    foamcase.write_mesh_case(mesh, d, stl, 4)
    bm = (mesh / "system" / "blockMeshDict").read_text()
    assert bm.count("hex (") == len(d.zsegs)
    assert len(list((mesh / "system").glob("topoSetDict.*"))) == len(d.boxes)
    assert "@" not in (mesh / "system" / "snappyHexMeshDict").read_text()
    # z = 0 must be a block boundary so the initial interface lies on cell faces.
    assert any(abs(s.z1) < 1e-15 for s in d.zsegs)

    (mesh / "constant" / "polyMesh").mkdir()
    case = tmp_path / "U1.000"
    foamcase.write_solver_case(case, mesh, speed=1.0, rho=999.1, nu=1.14e-6, lcb=0.5, n_procs=4,
                               max_iterations=3000, write_interval=500, turbulence_intensity=0.01,
                               viscosity_ratio=10.0, decay_control=True)
    assert (case / "constant" / "polyMesh").is_symlink()
    assert (case / "constant" / "polyMesh").resolve() == (mesh / "constant" / "polyMesh").resolve()
    u = (case / "0" / "U").read_text()
    assert "uniform (-1 0 0)" in u and "Umean           1;" in u
    assert "decayControl    yes;" in (case / "constant" / "turbulenceProperties").read_text()
    assert foamcase.request_stop(case)
    assert "stopAt          writeNow;" in (case / "system" / "controlDict").read_text()
    assert not foamcase.request_stop(case)
