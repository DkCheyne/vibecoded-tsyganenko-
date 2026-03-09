"""
Dipole tilt angle (psi) in GSM.

This module provides a lightweight, dependency-free approximation for the
geodipole tilt angle used by Tsyganenko/GEOPACK-style models.

Sign convention (GSM):
- +psi corresponds to the north geomagnetic dipole axis tilted sunward
  (toward +X_GSM). Around June solstice psi should be positive; around
  December solstice psi should be negative.

This sign convention is consistent with the tests in tests/test_coords.py and
the repository's GSM convention described in docs/theory/field_line_tracing.md.

Assumptions (explicit):
- We approximate the dipole axis by the Earth's rotation axis and compute the
  seasonal tilt from the Sun's declination. This is sufficient for sign and
  rough magnitude checks; it is not a full GEOPACK implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math


@dataclass(frozen=True)
class TiltResult:
    psi: float  # radians


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _day_of_year(dt_utc: datetime) -> int:
    return int(dt_utc.timetuple().tm_yday)


def dipole_tilt(dt: datetime) -> float:
    """
    Return dipole tilt angle psi (radians).

    This is a simple solar-declination-based approximation:
      psi ≈ +δ_sun
    where δ_sun is the Sun's declination (positive in northern summer).

    The previous implementation had the sign flipped, producing negative psi
    in June and positive in December, contradicting GSM tilt convention.
    """
    dt_utc = _to_utc(dt)
    n = _day_of_year(dt_utc)

    # Approximate solar declination (radians). Common simple formula:
    # δ = 23.44° * sin( 2π/365 * (N - 81) )
    # where N=81 ~ March equinox.
    delta = math.radians(23.44) * math.sin(2.0 * math.pi / 365.0 * (n - 81.0))

    # GSM dipole tilt sign: positive near June solstice.
    return float(delta)
