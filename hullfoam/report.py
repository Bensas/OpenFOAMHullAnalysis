"""Self-contained HTML comparison report plus CSV exports."""

from __future__ import annotations

import base64
import csv
import html
import json
import time
from pathlib import Path

import numpy as np

from . import plots
from .config import Config
from .forces import latest_free_surface, read_forces
from .pipeline import collect_results, speed_dirname
from .stlio import read_stl

CSS = """
:root { color-scheme: light; --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e;
        --muted:#898781; --grid:#e1e0d9; --good:#006300; --warn:#b26b00; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
       font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--grid); }
h3 { font-size: 15px; margin: 24px 0 8px; }
p, li { color: var(--ink2); max-width: 75ch; }
.sub { color: var(--muted); margin: 0 0 24px; }
.card { background: var(--surface); border: 1px solid rgba(11,11,11,.10); border-radius: 10px;
        padding: 16px; margin: 12px 0; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink2); font-weight: 600; background: var(--surface); position: sticky; top: 0; }
td.best { color: var(--good); font-weight: 600; }
.flag { color: var(--warn); font-weight: 600; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
img { max-width: 100%; height: auto; display: block; }
code { background: #f0efec; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
@media (max-width: 520px) { .grid2 { grid-template-columns: 1fr; } }
"""


def _img(path: Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img alt="{html.escape(Path(path).stem)}" src="data:image/png;base64,{data}">'


def _table(headers, rows, best_col=None) -> str:
    out = ["<table><thead><tr>"] + [f"<th>{html.escape(h)}</th>" for h in headers] + ["</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>")
        for i, c in enumerate(r):
            cls = ' class="best"' if best_col is not None and i == best_col and str(c).startswith("best") else ""
            out.append(f"<td{cls}>{c}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _f(v, fmt="{:.4g}"):
    return "–" if v is None else fmt.format(v)


def build_report(cfg: Config) -> Path:
    rho, nu = cfg.water.resolve()
    results = collect_results(cfg)
    rep = cfg.project_dir / "report"
    figs = rep / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    order = [h.name for h in cfg.hulls]

    hydros = {}
    for h in cfg.hulls:
        f = cfg.project_dir / h.name / "geometry" / "hydrostatics.json"
        if f.exists():
            hydros[h.name] = json.loads(f.read_text())

    # ---------------------------------------------------------------- CSV exports
    if results:
        keys = list(results[0].to_dict())
        with (rep / "results.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow(r.to_dict())
    if hydros:
        keys = ["hull"] + list(next(iter(hydros.values()))["hydrostatics"])
        with (rep / "hydrostatics.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for name, info in hydros.items():
                w.writerow({"hull": name, **info["hydrostatics"]})

    parts = [f"<h1>{html.escape(cfg.project)} — hull resistance comparison</h1>",
             f'<p class="sub">Generated {time.strftime("%Y-%m-%d %H:%M")} · {len(order)} hull(s) · '
             f'speeds {", ".join(f"{v:g}" for v in cfg.speeds)} m/s · mesh preset <code>{cfg.mesh.preset}</code> · '
             f'water ρ = {rho:.1f} kg/m³, ν = {nu:.4g} m²/s</p>']
    if cfg.mesh.preset == "coarse":
        parts.append('<p class="flag">Coarse mesh preset: friction is under-predicted by roughly 25%. '
                     'Use these results only to check the setup; re-run with the medium preset before '
                     'comparing hulls.</p>')

    # ---------------------------------------------------------------- hydrostatics
    if hydros:
        rows = []
        for name in order:
            if name not in hydros:
                continue
            h = hydros[name]["hydrostatics"]
            rows.append([html.escape(name), f"{h['mass']:.3g}", f"{h['lwl']:.3f}", f"{h['bwl']:.3f}",
                         f"{h['draft'] * 1e3:.1f}", f"{h['trim_deg']:+.2f}", f"{h['wetted_area']:.4f}",
                         f"{h['cb']:.3f}", f"{h['cp']:.3f}", f"{h['lwl'] / h['bwl']:.2f}",
                         f"{h['slenderness']:.2f}", f"{h['lcb_from_aft_wl'] / h['lwl']:.3f}"])
        parts += ["<h2>Hulls at rest</h2>",
                  "<p>Each hull floats at the draft that displaces its mass (and at the static trim, "
                  "where an LCG was given). These attitudes are held fixed during the CFD runs.</p>",
                  '<div class="card">', _table(
                      ["Hull", "Mass kg", "Lwl m", "Bwl m", "Draft mm", "Trim °", "Wetted m²", "Cb", "Cp",
                       "L/B", "L/∇^⅓", "LCB/Lwl"], rows), "</div>"]
        for name in order:
            w = hydros.get(name, {}).get("warnings") or []
            for msg in w:
                parts.append(f'<p class="flag">{html.escape(name)}: {html.escape(msg)}</p>')

    if not results:
        parts.append("<h2>Results</h2><p>No finished CFD runs yet.</p>")
        return _write(rep, parts)

    # ---------------------------------------------------------------- headline charts
    eff = cfg.analysis.propulsive_efficiency
    charts = [
        plots.line_chart(results, order, "speed", "r_total", title="Total resistance",
                         xlabel="speed [m/s]", ylabel="R_T [N]", path=figs / "resistance.png"),
        plots.line_chart(results, order, "speed", "pe", title="Effective power (R_T · V)",
                         xlabel="speed [m/s]", ylabel="P_E [W]", path=figs / "power.png"),
        plots.line_chart(results, order, "speed",
                         "wh_per_km_electrical" if eff else "wh_per_km",
                         title="Energy per kilometre" + (f" (at {eff:.0%} propulsive efficiency)" if eff else
                                                         " (effective, before propulsion losses)"),
                         xlabel="speed [m/s]", ylabel="Wh/km", path=figs / "energy.png"),
        plots.line_chart(results, order, "speed", "resistance_to_weight", scale=100,
                         title="Resistance-to-weight ratio", xlabel="speed [m/s]", ylabel="R_T / (m g) [%]",
                         path=figs / "rw.png"),
        plots.line_chart(results, order, "fn", "ct", scale=1e3, title="Total resistance coefficient",
                         subtitle="C_T on static wetted area", xlabel="Froude number Fn",
                         ylabel="C_T × 10³", path=figs / "ct.png"),
        plots.line_chart(results, order, "speed", lambda r: r.r_pressure / r.r_total, scale=100,
                         title="Pressure (wave + form) share of resistance", xlabel="speed [m/s]",
                         ylabel="R_pressure / R_T [%]", path=figs / "pressure_share.png"),
    ]
    parts += ["<h2>Comparison</h2>",
              "<p>Lower is better on every chart. Hollow markers flag runs whose force history had not "
              "settled within the tolerance; treat those points with caution.</p>",
              '<div class="grid2">'] + [f'<div class="card">{_img(c)}</div>' for c in charts] + ["</div>"]

    # ---------------------------------------------------------------- ranking per speed
    rows = []
    for v in cfg.speeds:
        rs = sorted([r for r in results if abs(r.speed - v) < 1e-9], key=lambda r: r.r_total)
        if not rs:
            continue
        best = rs[0].r_total
        for k, r in enumerate(rs):
            rows.append([f"{v:g}" if k == 0 else "", html.escape(r.hull), f"{r.r_total:.4g}",
                         "best" if k == 0 else f"+{100 * (r.r_total / best - 1):.1f}%",
                         f"{r.pe:.3g}", f"{(r.wh_per_km_electrical or r.wh_per_km):.3g}",
                         f"{100 * r.resistance_to_weight:.2f}"])
    masses = {round(h["hydrostatics"]["mass"], 6) for h in hydros.values()}
    parts += ["<h3>Ranking by total resistance at each speed</h3>",
              *(["<p>The hulls carry different masses, so compare R/W (resistance per unit weight) as "
                 "well as R_T.</p>"] if len(masses) > 1 else []),
              '<div class="card">',
              _table(["Speed m/s", "Hull", "R_T N", "vs best", "P_E W",
                      "Wh/km" + (" (electrical)" if eff else " (effective)"), "R/W %"], rows, best_col=3),
              "</div>"]

    # ---------------------------------------------------------------- full table
    rows = []
    for r in sorted(results, key=lambda r: (order.index(r.hull) if r.hull in order else 0, r.speed)):
        conv = "yes" if r.converged else f'<span class="flag">no</span>'
        rows.append([html.escape(r.hull), f"{r.speed:g}", f"{r.fn:.3f}", f"{r.re:.3g}", f"{r.r_total:.4g}",
                     f"{r.r_viscous:.4g}", f"{r.r_pressure:.4g}", f"{r.ct * 1e3:.3f}", f"{r.cf_ittc * 1e3:.3f}",
                     f"{r.cr * 1e3:.3f}", f"{r.pe:.3g}", f"{100 * r.resistance_to_weight:.2f}",
                     f"{r.lift_over_weight:.3f}", _f(r.yplus_avg, "{:.0f}"), f"{r.iterations}",
                     f"{100 * r.rel_std:.2f}", conv])
    parts += ["<h3>All results</h3>", '<div class="card">', _table(
        ["Hull", "V m/s", "Fn", "Re", "R_T N", "R_visc N", "R_press N", "C_T×10³", "C_F,ITTC×10³",
         "C_R×10³", "P_E W", "R/W %", "Lift/W", "y⁺ avg", "Iter", "σ %", "Converged"], rows), "</div>",
        "<p>C_R = C_T − C_F,ITTC-57 (residuary: wave + form). Lift/W compares the vertical hydrodynamic "
        "force with the weight: values below 1 mean the hull would sink further at speed (it is held "
        "fixed here), so resistance at high Fn is somewhat under-predicted for hulls with low values.</p>"]

    # ---------------------------------------------------------------- per hull detail
    parts.append("<h2>Per-hull detail</h2>")
    for hc in cfg.hulls:
        hull_dir = cfg.project_dir / hc.name
        prev = hull_dir / "geometry" / "preview.png"
        cases, waves = [], []
        for v in cfg.speeds:
            case = hull_dir / speed_dirname(v)
            if not (case / "result.json").exists():
                continue
            f = read_forces(case)
            if f is not None:
                cases.append((v, f["time"], -2.0 * f["total_x"]))
            pts = latest_free_surface(case)
            r = next((r for r in results if r.hull == hc.name and abs(r.speed - v) < 1e-9), None)
            if pts is not None and r is not None:
                waves.append((v, r.fn, pts))
        if not (prev.exists() or cases):
            continue
        parts.append(f"<h3>{html.escape(hc.name)}</h3>")
        if prev.exists():
            parts.append(f'<div class="card">{_img(prev)}</div>')
        if cases:
            c = plots.convergence_chart(hc.name, cases, cfg.solver.average_window,
                                        figs / f"{hc.name}_convergence.png")
            parts.append(f'<div class="card">{_img(c)}</div>')
        if waves:
            stl = hull_dir / "geometry" / "hull.stl"
            tris = read_stl(stl) if stl.exists() else None
            wv = plots.wave_patterns(hc.name, waves, tris, figs / f"{hc.name}_waves.png")
            parts.append(f'<div class="card">{_img(wv)}</div>')

    # ---------------------------------------------------------------- method
    s = cfg.solver
    parts += ["<h2>Method and limitations</h2><ul>",
              "<li>OpenFOAM v2412 <code>interFoam</code> (VOF, water + air), steady state reached with local "
              "time stepping; k-ω SST turbulence model with wall functions (Spalding); half domain with a "
              "symmetry plane at the centreline.</li>",
              f"<li>Forces are averaged over the last {s.average_window} iterations; a run counts as converged "
              f"when the standard deviation and the linear drift of R_T over that window are both below "
              f"{100 * s.convergence_tolerance:.1f}% of the mean.</li>",
              "<li>Fixed attitude: no dynamic sinkage or trim. This is accurate at low Froude numbers; above "
              "Fn ≈ 0.35 free-to-move hulls typically show several percent more resistance.</li>",
              "<li>Calm, deep water; bare hull (no appendages, propulsor or above-water air drag).</li>",
              "<li>Friction: the boundary layer is turbulent (log-law wall functions) except for roughly the "
              "first 10–15% of the length behind the bow. On the medium mesh, friction on a Wigley test hull "
              "matched turbulent flat-plate friction within about 1%. A real smooth hull at Re ≈ 10⁶ may "
              "keep a longer laminar region, and so have somewhat lower friction than computed. The bias is "
              "similar for all hulls, so rankings remain meaningful.</li>",
              "<li>Discretisation error depends on the mesh preset. <code>coarse</code> under-resolves the "
              "boundary layer (friction about 25% low) and is only for checking that a setup runs. Re-run "
              "the best candidates with <code>mesh: {preset: fine}</code> to confirm that their ranking "
              "holds.</li>",
              "</ul>",
              f'<p class="sub">CSV exports: <code>{html.escape(str(rep / "results.csv"))}</code>, '
              f'<code>{html.escape(str(rep / "hydrostatics.csv"))}</code></p>']
    return _write(rep, parts)


def _write(rep: Path, parts: list[str]) -> Path:
    page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>Hull resistance report</title>"
            f"<style>{CSS}</style></head><body><main>" + "\n".join(parts) + "</main></body></html>")
    out = rep / "report.html"
    out.write_text(page)
    return out
