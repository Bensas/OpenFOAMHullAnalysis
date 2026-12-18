"""Command-line interface:  hullfoam {inspect, run, report}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_inspect(a) -> int:
    from .geometry import place_hull
    from .meshdesign import design_mesh
    from .plots import hull_preview
    from .stlio import read_stl, write_stl
    from .water import water_properties

    rho = a.rho or water_properties(a.water, a.temperature)[0]
    placed = place_hull(read_stl(a.stl), units=a.units, up=a.up, forward=a.forward,
                        mass=a.mass, rho=rho, lcg=a.lcg, vcg=a.vcg)
    h = placed.hydro
    c = placed.check
    out = Path(a.out or Path(a.stl).with_suffix("")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    png = hull_preview(placed, out / "preview.png", title=Path(a.stl).stem)
    write_stl(out / "hull_cfd_frame.stl", placed.tris)

    print(f"\n{a.stl}")
    print(f"  triangles {c.n_triangles}, watertight: {'yes' if c.watertight else 'NO'}"
          f" (open edges {c.open_edges}, non-manifold {c.nonmanifold_edges})"
          + ("  [normals were inverted; fixed]" if c.flipped else ""))
    print(f"  port/starboard volume asymmetry: {100 * placed.symmetry_error:.2f}%")
    rows = [
        ("mass", h.mass, "kg"), ("water density", h.rho, "kg/m^3"), ("displaced volume", h.volume * 1e3, "L"),
        ("LOA", h.loa, "m"), ("BOA", h.boa, "m"), ("Lwl", h.lwl, "m"), ("Bwl", h.bwl, "m"),
        ("draft", h.draft * 1e3, "mm"), ("freeboard", h.freeboard * 1e3, "mm"), ("trim (+ bow down)", h.trim_deg, "deg"),
        ("wetted area", h.wetted_area, "m^2"), ("waterplane area", h.waterplane_area, "m^2"),
        ("LCB from aft end of WL", h.lcb_from_aft_wl, "m"), ("LCB / Lwl", h.lcb_from_aft_wl / h.lwl, "-"),
        ("Cb", h.cb, "-"), ("Cp", h.cp, "-"), ("Cm", h.cm, "-"), ("Cwp", h.cwp, "-"),
        ("L / vol^(1/3)", h.slenderness, "-"), ("Lwl / Bwl", h.lwl / h.bwl, "-"), ("Bwl / T", h.bwl / h.draft, "-"),
    ]
    for name, val, unit in rows:
        print(f"  {name:24s} {val:12.5g} {unit}")
    for w in placed.warnings:
        print(f"  WARNING: {w}")

    if a.speeds:
        d = design_mesh(h, a.speeds, a.preset)
        g = 9.80665
        print(f"\n  speeds: " + ", ".join(f"{v:g} m/s (Fn {v / (g * h.lwl) ** 0.5:.2f})" for v in a.speeds))
        print(f"  mesh preset '{a.preset}': ~{d.est_cells_before_snappy / 1e6:.2f}M cells before snappyHexMesh")
        for n in d.notes:
            print(f"  note: {n}")
    print(f"\n  preview: {png}\n  CFD-frame STL: {out / 'hull_cfd_frame.stl'}")
    return 0


def cmd_run(a) -> int:
    from .config import load_config
    from .pipeline import run_project
    from .report import build_report

    cfg = load_config(a.config)
    if a.procs:
        cfg.openfoam.n_procs = a.procs
    run_project(cfg, only=a.hull, dry_run=a.dry_run)
    if not a.dry_run:
        path = build_report(cfg)
        print(f"\nreport: {path}")
    return 0


def cmd_status(a) -> int:
    from .config import load_config
    from .forces import read_forces
    from .pipeline import speed_dirname

    cfg = load_config(a.config)
    print(f"project {cfg.project}  ({cfg.project_dir})")
    for hc in cfg.hulls:
        hd = cfg.project_dir / hc.name
        done = hd / "mesh" / ".done.json"
        mesh = json.loads(done.read_text()) if done.exists() else None
        print(f"  {hc.name}: mesh " + (f"{mesh.get('cells')} cells" if mesh else "not built"))
        for v in cfg.speeds:
            case = hd / speed_dirname(v)
            res = case / "result.json"
            if res.exists():
                r = json.loads(res.read_text())["result"]
                state = (f"done  R_T {r['r_total']:.4g} N  Ct {r['ct'] * 1e3:.3f}e-3  "
                         f"{'converged' if r['converged'] else 'NOT converged'} ({r['iterations']} it)")
            elif case.exists():
                f = read_forces(case)
                state = f"running/incomplete, {len(f['time']) if f else 0} iterations"
            else:
                state = "pending"
            print(f"      {v:6.3f} m/s  {state}")
    return 0


def cmd_report(a) -> int:
    from .config import load_config
    from .report import build_report

    path = build_report(load_config(a.config))
    print(f"report: {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hullfoam", description="Free-surface resistance analysis of "
                                 "displacement hulls with OpenFOAM (interFoam, fixed attitude).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect", help="hydrostatics + orientation preview of one STL (no CFD)")
    p.add_argument("stl")
    p.add_argument("--mass", type=float, required=True, help="displacement mass [kg]")
    p.add_argument("--units", default="mm", help="STL units: m, mm, cm, in, ft (default mm)")
    p.add_argument("--up", default="+y", help="model axis pointing up (default +y)")
    p.add_argument("--forward", default="+x", help="model axis pointing to the bow (default +x)")
    p.add_argument("--lcg", type=float, help="LCG [m] from the aft-most point; enables static trim")
    p.add_argument("--vcg", type=float, help="VCG [m] above the lowest point (used with --lcg)")
    p.add_argument("--water", default="fresh", choices=["fresh", "salt"])
    p.add_argument("--temperature", type=float, default=15.0, help="water temperature [C]")
    p.add_argument("--rho", type=float, help="override water density [kg/m^3]")
    p.add_argument("--speeds", type=float, nargs="*", help="speeds [m/s] to estimate the mesh for")
    p.add_argument("--preset", default="medium", choices=["coarse", "medium", "fine"])
    p.add_argument("--out", help="output folder (default: next to the STL)")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("run", help="run the full batch described by a YAML config")
    p.add_argument("config")
    p.add_argument("--hull", nargs="*", help="only these hull names")
    p.add_argument("--procs", type=int, help="override openfoam.n_procs")
    p.add_argument("--dry-run", action="store_true", help="write cases but do not run OpenFOAM")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status", help="show progress of a batch")
    p.add_argument("config")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("report", help="rebuild the comparison report from finished runs")
    p.add_argument("config")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
