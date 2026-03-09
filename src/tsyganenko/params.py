"""
TsyParams dataclass — input parameters for Tsyganenko external field models.

Fields
------
pdyn        : float  — Solar wind dynamic pressure (nPa)
dst         : float  — Dst geomagnetic index (nT)
by_imf      : float  — IMF By component in GSM (nT)
bz_imf      : float  — IMF Bz component in GSM (nT)
dipole_tilt : float  — Geodipole tilt angle psi (radians), default 0.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TsyParams:
    """Input parameters for Tsyganenko T96 (and related) external field models.

    All physical quantities use the unit conventions defined in AGENT.md:
    - Pressure in nanopascals (nPa)
    - Magnetic field components in nanotesla (nT)
    - Angles in radians (internal representation)

    Parameters
    ----------
    pdyn : float
        Solar wind dynamic pressure in nPa.  Typical range: 0.5 - 10 nPa.
    dst : float
        Dst geomagnetic index in nT.  Negative during storms (e.g. -100 nT).
    by_imf : float
        IMF By component in GSM coordinates, nT.
    bz_imf : float
        IMF Bz component in GSM coordinates, nT.  Negative = southward.
    dipole_tilt : float
        Geodipole tilt angle psi in radians.  Default 0.0 (no tilt).
        Positive psi means the north magnetic pole tilts toward the Sun.
    """

    pdyn: float
    dst: float
    by_imf: float
    bz_imf: float
    dipole_tilt: float = field(default=0.0)

    @classmethod
    def quiet(cls) -> TsyParams:
        """Typical quiet-time solar wind conditions."""
        return cls(pdyn=2.0, dst=-5.0, by_imf=0.0, bz_imf=1.0, dipole_tilt=0.0)

    @classmethod
    def storm(cls) -> TsyParams:
        """Typical moderate storm conditions."""
        return cls(pdyn=6.0, dst=-80.0, by_imf=-2.0, bz_imf=-10.0, dipole_tilt=0.0)

    def validate(self) -> None:
        """Raise ValueError if any parameter is out of physically reasonable bounds."""
        for name in ("pdyn", "dst", "by_imf", "bz_imf", "dipole_tilt"):
            v = getattr(self, name)
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v}")
        if self.pdyn < 0:
            raise ValueError(f"pdyn must be >= 0, got {self.pdyn}")
        if abs(self.dipole_tilt) > math.pi / 2:
            raise ValueError(
                f"dipole_tilt must be in [-pi/2, pi/2], got {self.dipole_tilt}"
            )
