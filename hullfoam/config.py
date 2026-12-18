"""Batch configuration (YAML) for hullfoam."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .water import water_properties

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class ConfigError(ValueError):
    pass


@dataclass
class OpenFOAMConfig:
    image: str = "opencfd/openfoam-default:2412"
    n_procs: int = 8


@dataclass
class WaterConfig:
    type: str = "fresh"          # fresh | salt | custom
    temperature_c: float = 15.0
    rho: float | None = None     # required for type: custom
    nu: float | None = None

    def resolve(self) -> tuple[float, float]:
        if self.type == "custom":
            if self.rho is None or self.nu is None:
                raise ConfigError("water.type 'custom' requires water.rho and water.nu")
            return float(self.rho), float(self.nu)
        rho, nu = water_properties(self.type, self.temperature_c)
        return (float(self.rho) if self.rho else rho), (float(self.nu) if self.nu else nu)


@dataclass
class HullConfig:
    name: str
    file: Path
    units: str = "mm"
    up: str = "+y"
    forward: str = "+x"
    mass_kg: float | None = None
    lcg_m: float | None = None   # from the aft-most point of the hull
    vcg_m: float | None = None   # from the lowest point of the hull


@dataclass
class MeshConfig:
    preset: str = "medium"       # coarse | medium | fine
    overrides: dict = field(default_factory=dict)


@dataclass
class SolverConfig:
    max_iterations: int = 5000
    min_iterations: int = 1500
    average_window: int = 400            # iterations used for the converged average
    convergence_tolerance: float = 0.01  # relative std and drift of R_T over the window
    write_interval: int = 500
    turbulence_intensity: float = 0.01
    viscosity_ratio: float = 10.0
    decay_control: bool = True           # keep free-stream turbulence from decaying (kOmegaSST)
    keep_processor_dirs: bool = False


@dataclass
class AnalysisConfig:
    propulsive_efficiency: float | None = None   # battery-to-thrust, for Wh/km estimates


@dataclass
class Config:
    project: str
    base_dir: Path
    output_dir: Path
    speeds: list[float]
    hulls: list[HullConfig]
    openfoam: OpenFOAMConfig = field(default_factory=OpenFOAMConfig)
    water: WaterConfig = field(default_factory=WaterConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    @property
    def project_dir(self) -> Path:
        return self.output_dir / self.project


def _build(cls, data: dict | None, where: str):
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}")
    return cls(**data)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.parent

    allowed = {"project", "output_dir", "speeds_mps", "hulls", "hull_defaults",
               "openfoam", "water", "mesh", "solver", "analysis"}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"unknown top-level key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")

    project = str(raw.get("project", path.stem))
    if not _NAME_RE.match(project):
        raise ConfigError(f"project name '{project}' may only contain letters, digits, '_', '-', '.'")

    speeds = raw.get("speeds_mps")
    if not speeds or not all(isinstance(v, (int, float)) and v > 0 for v in speeds):
        raise ConfigError("speeds_mps must be a non-empty list of positive speeds in m/s")
    speeds = sorted({float(v) for v in speeds})

    defaults = dict(raw.get("hull_defaults") or {})
    hulls = []
    names = set()
    for i, h in enumerate(raw.get("hulls") or []):
        merged = {**defaults, **(h or {})}
        if "file" not in merged:
            raise ConfigError(f"hulls[{i}]: 'file' is required")
        merged.setdefault("name", Path(merged["file"]).stem)
        hc = _build(HullConfig, merged, f"hulls[{i}]")
        if not _NAME_RE.match(hc.name):
            raise ConfigError(f"hulls[{i}]: name '{hc.name}' may only contain letters, digits, '_', '-', '.'")
        if hc.name in names:
            raise ConfigError(f"duplicate hull name '{hc.name}'")
        names.add(hc.name)
        hc.file = (base / hc.file).resolve()
        if not hc.file.exists():
            raise ConfigError(f"hull '{hc.name}': file not found: {hc.file}")
        if hc.mass_kg is None or hc.mass_kg <= 0:
            raise ConfigError(f"hull '{hc.name}': mass_kg (> 0) is required, in hull_defaults or per hull")
        hulls.append(hc)
    if not hulls:
        raise ConfigError("no hulls listed under 'hulls'")

    mesh_raw = dict(raw.get("mesh") or {})
    mesh = MeshConfig(preset=mesh_raw.pop("preset", "medium"), overrides=mesh_raw)

    cfg = Config(
        project=project,
        base_dir=base,
        output_dir=(base / raw.get("output_dir", "runs")).resolve(),
        speeds=speeds,
        hulls=hulls,
        openfoam=_build(OpenFOAMConfig, raw.get("openfoam"), "openfoam"),
        water=_build(WaterConfig, raw.get("water"), "water"),
        mesh=mesh,
        solver=_build(SolverConfig, raw.get("solver"), "solver"),
        analysis=_build(AnalysisConfig, raw.get("analysis"), "analysis"),
    )
    cfg.water.resolve()  # validate early
    s = cfg.solver
    if not 0 < s.average_window < s.max_iterations or s.min_iterations > s.max_iterations:
        raise ConfigError("solver: need 0 < average_window < max_iterations and min_iterations <= max_iterations")
    return cfg
