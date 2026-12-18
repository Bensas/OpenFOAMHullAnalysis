"""Water properties (density, kinematic viscosity) vs temperature.

Values follow ITTC Recommended Procedure 7.5-02-01-03 (2011), fresh water and sea water
at 35 g/kg salinity, rounded. Linear interpolation between tabulated temperatures.
"""

from __future__ import annotations

import numpy as np

_T = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
_TABLES = {
    # rho [kg/m^3], nu [1e-6 m^2/s]
    "fresh": (
        np.array([999.84, 999.97, 999.70, 999.10, 998.21, 997.05, 995.65]),
        np.array([1.7914, 1.5182, 1.3060, 1.1386, 1.0034, 0.8926, 0.8007]),
    ),
    "salt": (
        np.array([1028.11, 1027.68, 1026.95, 1025.97, 1024.76, 1023.33, 1021.73]),
        np.array([1.8284, 1.5650, 1.3550, 1.1892, 1.0543, 0.9430, 0.8500]),
    ),
}

AIR_RHO = 1.2
AIR_NU = 1.5e-5


def water_properties(kind: str = "fresh", temperature_c: float = 15.0) -> tuple[float, float]:
    """Return (rho [kg/m^3], nu [m^2/s]) for 'fresh' or 'salt' water."""
    if kind not in _TABLES:
        raise ValueError(f"unknown water type '{kind}', expected 'fresh', 'salt' or 'custom'")
    if not 0.0 <= temperature_c <= 30.0:
        raise ValueError("water temperature must be within 0-30 C (or use type: custom)")
    rho_t, nu_t = _TABLES[kind]
    return float(np.interp(temperature_c, _T, rho_t)), float(np.interp(temperature_c, _T, nu_t)) * 1e-6
