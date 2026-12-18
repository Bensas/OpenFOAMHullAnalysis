"""Resistance and efficiency metrics from the CFD forces."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .forces import WindowStats, window_stats
from .geometry import G, Hydrostatics


def ittc57_cf(re: float) -> float:
    """ITTC-1957 model-ship correlation line."""
    return 0.075 / (math.log10(re) - 2.0) ** 2


@dataclass
class RunResult:
    hull: str
    speed: float              # m/s
    fn: float                 # Froude number on Lwl
    re: float                 # Reynolds number on Lwl
    iterations: int
    converged: bool
    rel_std: float            # of R_T over the averaging window
    rel_drift: float
    r_total: float            # N (full hull)
    r_pressure: float         # N  (form + wave)
    r_viscous: float          # N  (skin friction)
    lift: float               # N, vertical force (buoyancy + dynamic)
    lift_over_weight: float   # < 1: hull would sink at speed; > 1: would rise
    ct: float                 # total resistance coefficient (on static wetted area)
    cp: float                 # pressure resistance coefficient
    cv: float                 # viscous (friction) coefficient from CFD
    cf_ittc: float            # ITTC-57 friction line
    cr: float                 # residuary = Ct - Cf_ITTC
    pe: float                 # effective power, W
    resistance_to_weight: float   # R_T / (m g)
    transport_efficiency: float   # (m g V) / P_E = (m g) / R_T
    wh_per_km: float              # effective energy per km (R_T x 1 km), Wh
    wh_per_km_electrical: float | None   # wh_per_km / propulsive efficiency
    yplus_avg: float | None
    yplus_max: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_result(hull: str, hydro: Hydrostatics, speed: float, nu: float, forces: dict,
                   window: int, tol: float, propulsive_efficiency: float | None,
                   yplus: dict | None) -> tuple[RunResult, WindowStats]:
    # Half model (symmetry plane) -> double; flow is along -x so drag is -Fx.
    rt = -2.0 * forces["total_x"]
    window = min(window, max(10, len(rt) // 2))
    stats = window_stats(rt, window, tol)
    if stats is None:
        raise ValueError("not enough force samples to evaluate the run")

    def mean_last(a: np.ndarray) -> float:
        return float(np.mean(a[-window:]))

    r_total = stats.mean
    r_p = -2.0 * mean_last(forces["pressure_x"])
    r_v = -2.0 * mean_last(forces["viscous_x"])
    lift = 2.0 * mean_last(forces["total_z"])
    weight = hydro.mass * G

    q_s = 0.5 * hydro.rho * speed ** 2 * hydro.wetted_area
    re = speed * hydro.lwl / nu
    cf = ittc57_cf(re)
    ct = r_total / q_s
    wh_km = r_total * 1000.0 / 3600.0

    res = RunResult(
        hull=hull, speed=speed, fn=speed / math.sqrt(G * hydro.lwl), re=re,
        iterations=int(forces["time"][-1]), converged=stats.converged,
        rel_std=stats.rel_std, rel_drift=stats.rel_drift,
        r_total=r_total, r_pressure=r_p, r_viscous=r_v,
        lift=lift, lift_over_weight=lift / weight,
        ct=ct, cp=r_p / q_s, cv=r_v / q_s, cf_ittc=cf, cr=ct - cf,
        pe=r_total * speed,
        resistance_to_weight=r_total / weight,
        transport_efficiency=weight / r_total,
        wh_per_km=wh_km,
        wh_per_km_electrical=(wh_km / propulsive_efficiency) if propulsive_efficiency else None,
        yplus_avg=yplus["average"] if yplus else None,
        yplus_max=yplus["max"] if yplus else None,
    )
    return res, stats
