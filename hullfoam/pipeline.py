"""End-to-end orchestration: geometry -> mesh -> one interFoam run per speed -> results."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from . import foamcase
from .analysis import RunResult, compute_result
from .config import Config, HullConfig
from .forces import read_forces, read_yplus, window_stats
from .geometry import PlacedHull, place_hull
from .meshdesign import MeshDesign, design_mesh
from .runner import FoamError, FoamRunner, Timer, check_docker
from .stlio import read_stl, write_stl

MARKER = ".hullfoam"


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def speed_dirname(v: float) -> str:
    return f"U{v:.3f}"


def _fresh_dir(path: Path) -> None:
    """Delete a previous hullfoam-generated directory and recreate it empty."""
    if path.exists():
        if not (path / MARKER).exists():
            raise FoamError(f"{path} exists but was not created by hullfoam; remove it manually")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / MARKER).touch()


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------

def prepare_geometry(hc: HullConfig, rho: float, out_dir: Path) -> PlacedHull:
    from .plots import hull_preview

    placed = place_hull(
        read_stl(hc.file), units=hc.units, up=hc.up, forward=hc.forward,
        mass=hc.mass_kg, rho=rho, lcg=hc.lcg_m, vcg=hc.vcg_m,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_stl(out_dir / "hull.stl", placed.tris, name="hull")
    info = {
        "source": str(hc.file), "units": hc.units, "up": hc.up, "forward": hc.forward,
        "hydrostatics": placed.hydro.to_dict(), "mesh_check": placed.check.__dict__,
        "symmetry_error": placed.symmetry_error, "warnings": placed.warnings,
    }
    (out_dir / "hydrostatics.json").write_text(json.dumps(info, indent=2))
    hull_preview(placed, out_dir / "preview.png", title=hc.name)
    return placed


def print_hydrostatics(name: str, placed: PlacedHull) -> None:
    h = placed.hydro
    _log(f"{name}: LOA {h.loa:.3f} m, Lwl {h.lwl:.3f} m, Bwl {h.bwl:.3f} m, draft {h.draft * 1000:.1f} mm, "
         f"trim {h.trim_deg:+.2f} deg, wetted area {h.wetted_area:.4f} m^2, Cb {h.cb:.3f}, Cp {h.cp:.3f}")
    for w in placed.warnings:
        _log(f"{name}: WARNING: {w}")


# --------------------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------------------

def _mesh_signature(stl: Path, design: MeshDesign, n_procs: int) -> str:
    h = hashlib.sha256(stl.read_bytes())
    h.update(json.dumps(design.to_dict(), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def parse_checkmesh(log: Path) -> dict:
    text = log.read_text(errors="replace") if log.exists() else ""
    cells = re.search(r"^\s*cells:\s+(\d+)", text, flags=re.M)
    failed = re.search(r"Failed (\d+) mesh checks", text)
    return {
        "cells": int(cells.group(1)) if cells else None,
        "ok": "Mesh OK." in text,
        "failed_checks": int(failed.group(1)) if failed else 0,
    }


def build_mesh(runner: FoamRunner | None, mesh_dir: Path, design: MeshDesign, stl: Path,
               n_procs: int) -> dict:
    sig = _mesh_signature(stl, design, n_procs)
    done = mesh_dir / ".done.json"
    if done.exists():
        info = json.loads(done.read_text())
        if info.get("signature") == sig:
            _log(f"  mesh up to date ({info.get('cells')} cells), reusing")
            return info
    _fresh_dir(mesh_dir)
    foamcase.write_mesh_case(mesh_dir, design, stl, n_procs)
    (mesh_dir / "design.json").write_text(json.dumps(design.to_dict(), indent=2, default=str))
    if runner is None:
        return {"signature": sig, "dry_run": True}

    t = Timer()
    _log(f"  meshing (estimated {design.est_cells_before_snappy / 1e6:.2f}M cells before snappyHexMesh) ...")
    runner.run(mesh_dir, foamcase.mesh_script(design), tag=f"{mesh_dir.parent.name}-mesh")
    info = parse_checkmesh(mesh_dir / "log.checkMesh")
    info["signature"] = sig
    _log(f"  mesh done in {t}: {info['cells']} cells, "
         + ("checkMesh OK" if info["ok"] else f"checkMesh reported {info['failed_checks']} failed check(s)"))
    done.write_text(json.dumps(info, indent=2))
    return info


# --------------------------------------------------------------------------------------
# Solver runs
# --------------------------------------------------------------------------------------

class ConvergenceMonitor:
    def __init__(self, case: Path, cfg: Config, label: str):
        self.case, self.cfg, self.label = case, cfg, label
        self.stop_requested = False
        self.last_print = 0.0
        self.t0 = time.time()

    def __call__(self) -> None:
        f = read_forces(self.case)
        if f is None:
            return
        s = self.cfg.solver
        rt = -2.0 * f["total_x"]
        n = len(rt)
        stats = window_stats(rt, s.average_window, s.convergence_tolerance)
        # Stop on a slightly stricter criterion so the final verdict (at `tol`) cannot flip.
        stop = window_stats(rt, s.average_window, 0.8 * s.convergence_tolerance)
        now = time.time()
        if now - self.last_print > 60:
            self.last_print = now
            rate = (now - self.t0) / max(n, 1)
            msg = f"    {self.label}: iter {n:5d}/{s.max_iterations}  R_T ~ {rt[-min(50, n):].mean():.4g} N"
            if stats:
                msg += f"  (window std {100 * stats.rel_std:.2f}%, drift {100 * stats.rel_drift:.2f}%)"
            msg += f"  ~{rate:.1f} s/iter"
            _log(msg)
        if not self.stop_requested and stop and stop.converged and n >= s.min_iterations:
            if foamcase.request_stop(self.case):
                self.stop_requested = True
                _log(f"    {self.label}: converged at iteration {n}, stopping")


def _run_signature(cfg: Config, mesh_sig: str, speed: float, rho: float, nu: float) -> str:
    solver = {k: v for k, v in asdict(cfg.solver).items() if k != "keep_processor_dirs"}
    payload = {"mesh": mesh_sig, "speed": speed, "rho": rho, "nu": nu, "solver": solver}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _load_result(cfg: Config, saved: dict) -> RunResult:
    r = RunResult(**saved["result"])
    eff = cfg.analysis.propulsive_efficiency   # may have changed since the run
    r.wh_per_km_electrical = r.wh_per_km / eff if eff else None
    return r


def run_speed(runner: FoamRunner | None, cfg: Config, hc: HullConfig, placed: PlacedHull,
              mesh_dir: Path, mesh_sig: str, speed: float, rho: float, nu: float) -> RunResult | None:
    case = mesh_dir.parent / speed_dirname(speed)
    result_file = case / "result.json"
    run_sig = _run_signature(cfg, mesh_sig, speed, rho, nu)
    if result_file.exists():
        saved = json.loads(result_file.read_text())
        if saved.get("run_signature") == run_sig:
            _log(f"  {speed:.3f} m/s: already done, reusing result")
            return _load_result(cfg, saved)

    _fresh_dir(case)
    s = cfg.solver
    foamcase.write_solver_case(
        case, mesh_dir, speed=speed, rho=rho, nu=nu, lcb=placed.hydro.lcb,
        n_procs=cfg.openfoam.n_procs, max_iterations=s.max_iterations,
        write_interval=s.write_interval, turbulence_intensity=s.turbulence_intensity,
        viscosity_ratio=s.viscosity_ratio, decay_control=s.decay_control,
    )
    if runner is None:
        return None

    t = Timer()
    _log(f"  {speed:.3f} m/s: running interFoam on {cfg.openfoam.n_procs} cores ...")
    steps = foamcase.solver_script(cfg.openfoam.n_procs) + [("reconstructPar -latestTime", "reconstructPar")]
    runner.run(case, steps, tag=f"{hc.name}-{speed_dirname(speed)}",
               monitor=ConvergenceMonitor(case, cfg, f"{speed:.3f} m/s"))
    if not s.keep_processor_dirs:
        for p in case.glob("processor*"):
            shutil.rmtree(p, ignore_errors=True)

    forces = read_forces(case)
    if forces is None:
        raise FoamError(f"no force output found in {case}/postProcessing/forces")
    res, stats = compute_result(
        hc.name, placed.hydro, speed, nu, forces, s.average_window, s.convergence_tolerance,
        cfg.analysis.propulsive_efficiency, read_yplus(case),
    )
    result_file.write_text(json.dumps(
        {"run_signature": run_sig, "mesh_signature": mesh_sig, "result": res.to_dict(), "window": stats.to_dict(), "wall_time": str(t)},
        indent=2))
    flag = "" if res.converged else "  [NOT CONVERGED - treat with caution]"
    _log(f"  {speed:.3f} m/s done in {t}: R_T = {res.r_total:.4g} N (Fn {res.fn:.3f}, "
         f"Ct {res.ct * 1e3:.3f}e-3, P_E {res.pe:.3g} W){flag}")
    return res


def run_project(cfg: Config, only: list[str] | None = None, dry_run: bool = False) -> list[RunResult]:
    rho, nu = cfg.water.resolve()
    _log(f"project '{cfg.project}': {len(cfg.hulls)} hull(s) x {len(cfg.speeds)} speed(s); "
         f"water rho = {rho:.2f} kg/m^3, nu = {nu:.4g} m^2/s")
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    runner = None
    if not dry_run:
        ncpu = check_docker(cfg.openfoam.image)
        if cfg.openfoam.n_procs > ncpu:
            _log(f"WARNING: n_procs = {cfg.openfoam.n_procs} but Docker has only {ncpu} CPUs; using {ncpu}")
            cfg.openfoam.n_procs = ncpu
        runner = FoamRunner(cfg.openfoam.image, cfg.project_dir)

    results: list[RunResult] = []
    hulls = [h for h in cfg.hulls if not only or h.name in only]
    if only and len(hulls) != len(set(only)):
        missing = set(only) - {h.name for h in hulls}
        raise ValueError(f"unknown hull name(s): {sorted(missing)}")

    failures = []
    for hc in hulls:
        hull_dir = cfg.project_dir / hc.name
        hull_dir.mkdir(parents=True, exist_ok=True)
        try:
            placed = prepare_geometry(hc, rho, hull_dir / "geometry")
            print_hydrostatics(hc.name, placed)
            if not placed.check.watertight:
                raise FoamError("the STL is not watertight; export a closed solid body and retry")
            design = design_mesh(placed.hydro, cfg.speeds, cfg.mesh.preset, cfg.mesh.overrides)
            for note in design.notes:
                _log(f"{hc.name}: note: {note}")
            mesh_info = build_mesh(runner, hull_dir / "mesh", design, hull_dir / "geometry" / "hull.stl",
                                   cfg.openfoam.n_procs)
        except (FoamError, ValueError) as e:
            _log(f"{hc.name}: FAILED, skipping this hull: {e}")
            failures.append(f"{hc.name}: {e}")
            continue
        for v in cfg.speeds:
            try:
                r = run_speed(runner, cfg, hc, placed, hull_dir / "mesh", mesh_info["signature"], v, rho, nu)
            except FoamError as e:
                _log(f"  {v:.3f} m/s FAILED: {e}")
                failures.append(f"{hc.name} @ {v:g} m/s: {str(e).splitlines()[0]}")
                continue
            if r:
                results.append(r)
    if dry_run:
        _log(f"dry run: cases written under {cfg.project_dir}")
    if failures:
        _log(f"{len(failures)} failure(s):\n  " + "\n  ".join(failures))
    return results


def collect_results(cfg: Config) -> list[RunResult]:
    out = []
    for hc in cfg.hulls:
        for v in cfg.speeds:
            f = cfg.project_dir / hc.name / speed_dirname(v) / "result.json"
            if f.exists():
                out.append(_load_result(cfg, json.loads(f.read_text())))
    return out
