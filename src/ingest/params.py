"""
src/ingest/params.py
--------------------
Canonical SolarWindParams dataclass and derivation helpers.

Units
-----
Pdyn    : nPa
By_imf  : nT
Bz_imf  : nT
Dst     : nT
symh    : nT
Vsw     : km/s
tilt_rad: radians
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SolarWindParams:
    """
    Canonical container for solar wind and geomagnetic index parameters
    required by the Tsyganenko models.

    All fields use SI-derived units consistent with the model inputs:
    pressures in nPa, fields in nT, velocities in km/s, angles in radians.

    Parameters
    ----------
    Pdyn : float
        Solar wind dynamic pressure (nPa).
    By_imf : float
        IMF B_y component in GSM (nT).
    Bz_imf : float
        IMF B_z component in GSM (nT).
    Dst : float
        Disturbance storm time index (nT).
    symh : float, optional
        SYM-H index (nT).  Higher cadence proxy for Dst.
    Vsw : float, optional
        Solar wind bulk speed (km/s).
    tilt_rad : float, optional
        Geodipole tilt angle ψ (radians).
    """

    Pdyn: float
    By_imf: float
    Bz_imf: float
    Dst: float
    symh: Optional[float] = None
    Vsw: Optional[float] = None
    tilt_rad: Optional[float] = None

    @staticmethod
    def derive_pdyn(density: float = 0, speed: float = 0, **kwargs: float) -> float:
        """Compute dynamic pressure from proton density (cm^-3) and speed (km/s).

        P_dyn = 1.6726e-6 * n * v^2  [nPa]
        """
        n = density or kwargs.get("n_cm3", 0)
        v = speed or kwargs.get("v_kms", 0)
        return derive_dynamic_pressure(n, v)


def derive_dynamic_pressure(n_cm3: float, v_kms: float) -> float:
    """
    Derive solar wind dynamic pressure from number density and bulk speed.

    Formula
    -------
    P_dyn = m_p · n · v² × 1.6726×10⁻⁶  (nPa)

    where:
      m_p = 1.6726×10⁻²⁷ kg  (proton mass)
      n   in cm⁻³  → converted to m⁻³ by ×10⁶
      v   in km/s  → converted to m/s by ×10³
      result in Pa → converted to nPa by ×10⁹

    Combining:
      P = m_p · (n × 10⁶) · (v × 10³)² Pa
        = m_p · n · v² × 10¹² Pa
        = m_p · n · v² × 10¹² × 10⁹ nPa  ... wait, Pa→nPa is ×10⁹
      P_nPa = 1.6726×10⁻²⁷ · n · v² · 10¹² · 10⁹
            = 1.6726×10⁻²⁷ · n · v² · 10²¹
            = 1.6726×10⁻⁶ · n · v²

    Parameters
    ----------
    n_cm3 : float
        Solar wind proton number density (cm⁻³).
    v_kms : float
        Solar wind bulk speed (km/s).

    Returns
    -------
    float
        Dynamic pressure in nPa.

    References
    ----------
    Standard formula; see e.g. Baumjohann & Treumann (1996),
    "Basic Space Plasma Physics", Imperial College Press.
    """
    _MP_KG = 1.6726e-27  # proton mass, kg
    # P [nPa] = m_p [kg] * n [cm^-3 -> m^-3 * 1e6] * v^2 [km/s -> m/s * 1e3]^2 * 1e9 [Pa->nPa]
    # = m_p * n * 1e6 * v^2 * 1e6 * 1e9
    # = m_p * n * v^2 * 1e21
    # = 1.6726e-27 * n * v^2 * 1e21
    # = 1.6726e-6 * n * v^2
    return _MP_KG * n_cm3 * (v_kms ** 2) * 1.0e21
