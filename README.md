# hullfoam

Automated calm-water resistance analysis of **displacement hulls** with OpenFOAM.
Give it STL files and a displacement mass. It floats each hull at the correct draft
(and optionally trim), builds a free-surface CFD mesh, runs OpenFOAM's `interFoam` solver at
each speed, and writes a comparison report: resistance, effective power, energy per km,
resistance coefficients, convergence histories and wave patterns.

It was built for comparing hull candidates for a ~1 m autonomous surface vessel (ASV), but
every size is derived from the hull length, so other sizes work too.

```
STL ──► orient + check ──► hydrostatics (draft from mass) ──► blockMesh + refineMesh + snappyHexMesh
                                                                        │ (one mesh per hull)
                         report.html + CSV ◄── forces ◄── interFoam (VOF, LTS) per speed
```

## Requirements

- Docker Desktop, running. The default image `opencfd/openfoam-default:2412` is native arm64,
  so it runs at full speed on Apple Silicon. Give Docker at least as many CPUs as `n_procs`
  (Docker Desktop → Settings → Resources).
- Python ≥ 3.10 with `numpy`, `pyyaml`, `matplotlib`.

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

## Quick start

1. **Export each hull as STL.** In Fusion 360: right-click the body → *Save As Mesh* → STL
   (binary), refinement *High*. The body must be a closed solid that includes the deck. Fusion's
   default units (mm) and orientation (**Y up**) match the tool's defaults. You also need to know
   which model axis points to the **bow** (default `+x`).

2. **Check the orientation and hydrostatics** before spending CPU hours:

   ```bash
   .venv/bin/hullfoam inspect hulls/my_hull.stl --mass 4.0 --up +y --forward +x --speeds 0.5 1 1.5
   ```

   This prints the draft, wetted area, Cb/Cp, a watertightness check and the estimated mesh size.
   It also writes `preview.png`, showing profile, plan and body views with the waterline, so you
   can confirm the bow is at +x and the hull floats the right way up.

3. **Describe the batch** in a YAML file (see [`examples/asv_hulls.yaml`](examples/asv_hulls.yaml)):

   ```yaml
   project: asv_round1
   speeds_mps: [0.5, 0.75, 1.0, 1.25, 1.5]
   hull_defaults: {units: mm, up: +y, forward: +x, mass_kg: 4.0}
   mesh: {preset: medium}
   hulls:
     - {name: hull_a, file: hulls/hull_a.stl}
     - {name: hull_b, file: hulls/hull_b.stl, mass_kg: 4.3}
   ```

4. **Run** it, then open `runs/<project>/report/report.html`:

   ```bash
   .venv/bin/hullfoam run asv_round1.yaml
   ```

   Runs are resumable: finished meshes and speeds are reused when the inputs haven't changed, so an
   interrupted batch picks up where it stopped. Useful flags:
   - `--hull hull_b` runs only one hull.
   - `--dry-run` writes the OpenFOAM cases without running them.
   - `hullfoam report <cfg>` rebuilds the report on its own.

## Configuration reference

| Key | Default | Meaning |
|---|---|---|
| `speeds_mps` | – | Speeds in m/s. One interFoam run per hull per speed. |
| `hull_defaults` / `hulls[]` | | Per-hull keys: `name`, `file`, `units` (m/mm/cm/in/ft), `up`, `forward` (±x/±y/±z), `mass_kg`, and optionally `lcg_m`/`vcg_m`. |
| `lcg_m`, `vcg_m` | none | LCG measured from the aft-most point, VCG above the lowest point (m). With `lcg_m` set, the static trim is solved as well as the draft. Without it, the hull floats at its modelled trim. |
| `water.type` | `fresh` | `fresh`, `salt` (ITTC tables, 0–30 °C via `temperature_c`), or `custom` with `rho` and `nu`. |
| `openfoam.n_procs` | 8 | MPI ranks per run. |
| `openfoam.image` | `opencfd/openfoam-default:2412` | Docker image (OpenFOAM ESI). |
| `mesh.preset` | `medium` | `coarse` (~0.1M cells; checks that a setup runs, friction is ~25% low), `medium` (~0.4–0.7M, default), `fine` (~2–3M, verification). Individual preset values can be overridden, e.g. `mesh: {preset: medium, levels: 6}`. |
| `solver.max_iterations` | 5000 | Upper limit on local-time-stepping iterations. |
| `solver.min_iterations` | 1500 | No convergence stop before this. |
| `solver.average_window` | 400 | Number of final iterations averaged for the reported forces. |
| `solver.convergence_tolerance` | 0.01 | Relative std and drift of R_T over the window. The run stops early once met. |
| `solver.turbulence_intensity`, `viscosity_ratio`, `decay_control` | 0.01, 10, true | Inflow turbulence settings; see *Modelling notes*. |
| `analysis.propulsive_efficiency` | none | Battery-to-thrust efficiency. Used only for the "Wh/km (electrical)" estimate. |

## What gets computed

For each hull and speed:

- **R_T**: total resistance [N], split into **viscous** (skin friction) and **pressure**
  (wave + viscous form) components.
- **C_T, C_V, C_P**: coefficients based on the static wetted area. **C_F,ITTC-57** is the
  ITTC-1957 friction line, and **C_R = C_T − C_F** is the residuary part.
- **P_E = R_T·V**: effective power. **Wh/km**: energy per distance (R_T × 1 km), optionally
  divided by a propulsive efficiency. For a battery ASV this is the metric that sets range.
- **R_T/(m g)**: resistance-to-weight ratio. Its inverse is the transport efficiency.
- **Lift/W**: vertical hydrodynamic force over weight. It shows how far the fixed-attitude
  assumption is from free running (below 1 means the hull would sink further at speed).
- **y⁺**: average and maximum on the hull, plus convergence statistics.

The report ranks the hulls at every speed and shows the resistance, power, energy, C_T–Fn and
pressure-share curves. It also includes each hull's preview, convergence history and
free-surface elevation map. `results.csv` and `hydrostatics.csv` hold every number.
[`examples/sample_report_coarse.html`](examples/sample_report_coarse.html) is a sample: the two
example hulls at three speeds. It used the coarse preset, so it only shows the format; its
numbers are not accurate.

## How it works

**Geometry** ([`geometry.py`](hullfoam/geometry.py)). The STL is scaled to metres and rotated into the
CFD frame: bow at +x, y to port, z up. It is checked for closure and consistent normals,
centred, and floated by bisection on the waterline height until the displaced volume equals
`mass / rho`. Volume, centre of buoyancy, wetted area, waterplane and sectional areas all come from
divergence-theorem integrals over the clipped surface, so no cap faces are needed. With an LCG
given, the trim is solved as well, by rotating the hull about G until LCB is directly below it.

**Domain and mesh** ([`meshdesign.py`](hullfoam/meshdesign.py), [`foamcase.py`](hullfoam/foamcase.py)). This
follows OpenFOAM's DTC hull tutorial. The domain is a half-domain (symmetry plane at the
centreline) extending 1.5 L ahead, 3.5 L behind, 2 L to the side and 1.5 L below the hull. The
background mesh is fine and uniform in z through a band around the free surface, sized from the
stagnation head of the fastest speed, and graded coarser above and below. Nested boxes around the
hull are refined only in x and y (topoSet + refineMesh). For the medium and fine presets, a thin
shell of cells around the hull surface is then refined once more in all three directions.
snappyHexMesh only snaps to the hull and adds boundary layers: its octree refiner cannot split
cells that refineMesh has already cut.

**Solver**. `interFoam` with local time stepping (pseudo-transient, steady state), VOF with MULES,
k-ω SST turbulence with Spalding wall functions, and the DTC tutorial's boundary conditions.
Inlet: fixed velocity and water level. Outlet: `outletPhaseMeanVelocity` with
`variableHeightFlowRate`. Atmosphere: total pressure. Forces are written every iteration. A
monitor in Python watches them and stops the run (with a final write) once R_T has settled.

**Output per run** (`runs/<project>/<hull>/U<speed>/`). This is a complete OpenFOAM case.
`case.foam` opens directly in ParaView. The latest fields are reconstructed;
`postProcessing/` holds the forces, y⁺ and the free-surface iso-surface. Each run's
`log.*` files are next to it.

## Modelling notes and limitations

- **Fixed attitude.** Sinkage and trim at speed are not simulated. This is accurate for
  Fn ≲ 0.3; above Fn ≈ 0.35, free-running hulls typically show several percent more resistance.
  Check the Lift/W column.
- **Transition and friction.** At Re ≈ 10⁶, part of a smooth real hull stays laminar. In the
  k-ω SST results, roughly the first 10–15% of the length behind the bow shows laminar-level
  shear, with a turbulent boundary layer (log-law wall functions) behind it. Inflow-turbulence
  settings (`turbulence_intensity`, `viscosity_ratio`, `decay_control`) changed friction by less
  than 1% in tests on the Wigley hull, so they are not a useful tuning knob. Absolute friction
  depends mostly on boundary-layer resolution, so compare hulls on the same preset (see
  *Validation*).
- Calm deep water, bare hull: no appendages, propeller, air drag or waves.
- **Mesh dependence.** `medium` is a sensible default for ranking hulls. Run the leading
  candidates again with `fine` to confirm the ranking holds before relying on small differences
  (< 3–5%).
- Hulls must be port/starboard symmetric because of the half domain. The tool warns if the two
  halves differ by more than 2% in volume.

## Validation (Wigley hull, L = 1 m, Fn = 0.32, Re = 8.8·10⁵)

The standard Wigley benchmark form (L/B = 10, B/T = 1.6) is generated by
`examples/make_wigley.py` in Fusion-style coordinates (mm, Y up), so the orientation and units
handling get exercised too.

- **Hydrostatics:** reproduce the analytic values. Cb = 0.444 (exact 4/9); Cp, Cm and Cwp = 0.667
  (exact 2/3); draft within 0.04 mm of design for the design displacement.
- **CFD:**

| | coarse (68k cells) | medium (420k cells) | reference |
|---|---|---|---|
| C_V (friction) ×10³ | 3.43 | **4.54** | ≈ 4.5–4.6, turbulent flat plate (Schoenherr/Katsui) at this Re |
| C_P (pressure) ×10³ | 1.87 | 1.75 | |
| C_T ×10³ | 5.30 | **6.29** | |
| C_R = C_T − C_F,ITTC ×10³ | 0.48 | 1.47 | |
| iterations | 900 (fixed, test runs) | 4000 (converged) | |

The **coarse** preset under-resolves the boundary layer, with only about 4 cells across it. This
under-predicts friction by about 25%, so use coarse only to check that a setup runs, never for
numbers. The **medium** preset recovers flat-plate friction within about 1% and gives a
well-defined Kelvin wave pattern.

## Runtime (Apple M1 Pro, Docker; coarse and medium measured)

| preset | cells (1 m hull) | meshing | solver speed | per speed (to convergence) |
|---|---|---|---|---|
| coarse | 0.07–0.1M | ~20 s | ~0.16 s/iter (8 ranks) | ~3–8 min |
| medium | 0.4–0.7M | ~2 min | ~0.55 s/iter (6 ranks) | ~35–45 min (3500–5000 iterations) |
| fine | 2–3M | ~10 min (estimate) | ~2–3 s/iter (estimate) | several hours (estimate) |

A batch of 3 hulls × 5 speeds on `medium` is therefore an overnight run (~10 h). Run one batch at
a time: two simultaneous runs oversubscribe the CPU, and both slow down by more than 2×.

## Testing

```bash
.venv/bin/pip install pytest && .venv/bin/python -m pytest tests
python examples/make_wigley.py -o examples/hulls/wigley.stl   # benchmark Wigley hull (Fusion-style mm, Y up)
```
