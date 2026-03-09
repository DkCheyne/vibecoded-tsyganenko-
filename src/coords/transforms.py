"""
Coordinate transforms for magnetospheric physics.

Implements rotations between GEI, GEO, GSE, GSM, and SM frames following
Hapgood (1992) and Russell (1971) conventions.

All angles are in radians internally. Positions in Earth radii (Re).

References:
    Hapgood, M. A. (1992). Space physics coordinate transformations:
        A user guide. Planet. Space Sci., 40(5), 711-717.
    Russell, C. T. (1971). Geophysical coordinate transformations.
        Cosmic Electrodynamics, 2, 184-196.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Union

import numpy as np

# ---------------------------------------------------------------------------
# Dipole axis in GEO (geocentric geographic) coordinates
# IGRF-13 epoch 2020.0 values (g10, g11, h11) define the dipole direction.
# Source: Alken et al. (2021), IGRF-13 coefficients.
# The dipole axis (toward north geomagnetic pole) in GEO:
#   m = (g11/|g1|, h11/|g1|, -g10/|g1|)
# where |g1| = sqrt(g10^2 + g11^2 + h11^2)
# Reference: GEOPACK convention; Hapgood (1992).
# ---------------------------------------------------------------------------

# IGRF-13 epoch 2020.0 degree-1 Gauss coefficients (nT)
# Source: Alken et al. (2021), Table 1
_G10 = -29404.5
_G11 = -1450.9
_H11 = 4652.5

def dipole_axis_geo(dt: datetime | None = None) -> np.ndarray:
    """
    Return the unit vector of Earth's magnetic dipole axis in GEO coordinates.

    The dipole axis points toward the north geomagnetic pole.
    Uses IGRF-13 epoch 2020.0 degree-1 coefficients.

    Parameters
    ----------
    dt : datetime, optional
        Ignored (epoch-fixed for now). Reserved for future secular variation.

    Returns
    -------
    np.ndarray, shape (3,)
        Unit vector toward north geomagnetic pole in GEO.
    """
    g10, g11, h11 = _G10, _G11, _H11
    mag = math.sqrt(g10**2 + g11**2 + h11**2)
    mx = g11 / mag
    my = h11 / mag
    mz = -g10 / mag
    return np.array([mx, my, mz], dtype=np.float64)


# ---------------------------------------------------------------------------
# Julian Day and time utilities
# ---------------------------------------------------------------------------

def datetime_to_mjd2000(dt: datetime) -> float:
    """Days since J2000.0 epoch (2000 Jan 1.5 = JD 2451545.0)."""
    return _days_since_j2000(dt)


def datetime_to_j2000_centuries(dt: datetime) -> float:
    """Julian centuries since J2000.0."""
    return _days_since_j2000(dt) / 36525.0


def _julian_day(dt: datetime) -> float:
    """
    Compute the Julian Day Number (JD) for a UTC datetime.

    Reference: Hapgood (1992), Appendix; standard astronomical formula.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    y = dt.year
    m = dt.month
    d = dt.day
    h = dt.hour + dt.minute / 60.0 + dt.second / 3600.0 + dt.microsecond / 3.6e9
    A = int((14 - m) / 12)
    Y = y + 4800 - A
    M = m + 12 * A - 3
    JDN = d + int((153 * M + 2) / 5) + 365 * Y + int(Y / 4) - int(Y / 100) + int(Y / 400) - 32045
    JD = JDN + (h - 12.0) / 24.0
    return JD


def _days_since_j2000(dt: datetime) -> float:
    """Days since J2000.0 epoch (2000 Jan 1.5 = JD 2451545.0)."""
    JD = _julian_day(dt)
    return JD - 2451545.0


def greenwich_sidereal_time(dt: datetime) -> float:
    """
    Compute Greenwich Mean Sidereal Time (GMST) in radians.

    Reference: Hapgood (1992), Eq. A1; Astronomical Almanac.

    Returns
    -------
    float
        GMST in radians, in [0, 2pi).
    """
    T = _days_since_j2000(dt) / 36525.0
    gmst_deg = (280.46061837
                + 360.98564736629 * _days_since_j2000(dt)
                + 0.000387933 * T**2
                - T**3 / 38710000.0)
    gmst_rad = math.radians(gmst_deg % 360.0)
    return gmst_rad


def _sun_ecliptic_longitude(dt: datetime) -> tuple[float, float]:
    """
    Compute the Sun's ecliptic longitude and the obliquity of the ecliptic.

    Returns (lambda_sun_rad, epsilon_rad).

    Reference: Hapgood (1992), Eqs. A2-A5; low-precision solar coordinates.
    """
    T = _days_since_j2000(dt) / 36525.0
    D = _days_since_j2000(dt)

    L0 = 280.46646 + 0.9856474 * D
    M = 357.52911 + 0.9856003 * D
    M_rad = math.radians(M % 360.0)

    C = (1.914602 - 0.004817 * T - 0.000014 * T**2) * math.sin(M_rad)
    C += (0.019993 - 0.000101 * T) * math.sin(2 * M_rad)
    C += 0.000289 * math.sin(3 * M_rad)

    sun_lon = (L0 + C) % 360.0
    epsilon = 23.439291111 - 0.013004167 * T - 1.638889e-7 * T**2 + 5.036111e-7 * T**3

    return math.radians(sun_lon), math.radians(epsilon)


def sun_ecliptic_longitude(dt: datetime) -> float:
    """Sun's ecliptic longitude in radians."""
    lam, _eps = _sun_ecliptic_longitude(dt)
    return lam


def obliquity(dt: datetime) -> float:
    """Obliquity of the ecliptic in radians."""
    _lam, eps = _sun_ecliptic_longitude(dt)
    return eps


def sun_direction_gei(dt: datetime) -> np.ndarray:
    """
    Unit vector from Earth to Sun in GEI coordinates.

    Reference: low-precision solar position from Hapgood (1992).
    """
    lam, eps = _sun_ecliptic_longitude(dt)
    x = math.cos(lam)
    y = math.cos(eps) * math.sin(lam)
    z = math.sin(eps) * math.sin(lam)
    return np.array([x, y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Rotation matrix builders
# ---------------------------------------------------------------------------

def _rot_x(angle: float) -> np.ndarray:
    """Rotation matrix about X axis by angle (radians)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    """Rotation matrix about Y axis by angle (radians)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    """Rotation matrix about Z axis by angle (radians)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Frame transformation matrices
# Reference: Hapgood (1992), Table 1 and Appendix
# ---------------------------------------------------------------------------

def geo_to_gei_matrix(dt: datetime) -> np.ndarray:
    """
    Rotation matrix from GEO to GEI.

    R_GEO->GEI = Rz(-GMST)

    Reference: Hapgood (1992), T1 transform.
    """
    gmst = greenwich_sidereal_time(dt)
    return _rot_z(-gmst)


def gei_to_gse_matrix(dt: datetime) -> np.ndarray:
    """
    Rotation matrix from GEI to GSE.

    GSE: X toward Sun, Z toward ecliptic north.

    R_GEI->GSE = Rz(-lambda) @ Rx(-epsilon)

    Verification: Sun in GEI ~ (cos(l), cos(e)sin(l), sin(e)sin(l))
      Rx(-e) maps to (cos(l), sin(l), 0) [ecliptic]
      Rz(-l) maps to (1, 0, 0) = GSE X

    Reference: Hapgood (1992), T2 transform.
    """
    lambda_sun, epsilon = _sun_ecliptic_longitude(dt)
    return _rot_z(-lambda_sun) @ _rot_x(-epsilon)


def gse_to_gsm_matrix(dt: datetime) -> np.ndarray:
    """
    Rotation matrix from GSE to GSM.

    GSM: X toward Sun, Z in plane containing dipole and X, Y completes triad.

    The rotation is about X by angle mu where mu = atan2(m_y, m_z) in GSE.
    Rx(mu) zeroes the Y-component and keeps Z positive.

    Reference: Hapgood (1992), T3 transform; Russell (1971).
    """
    m_geo = dipole_axis_geo(dt)
    R_geo_gei = geo_to_gei_matrix(dt)
    m_gei = R_geo_gei @ m_geo
    R_gei_gse = gei_to_gse_matrix(dt)
    m_gse = R_gei_gse @ m_gei

    mu = math.atan2(m_gse[1], m_gse[2])
    return _rot_x(mu)


def gsm_to_sm_matrix(dt: datetime) -> np.ndarray:
    """
    Rotation matrix from GSM to SM.

    SM: Z aligned with dipole, Y = Y_GSM.
    Rotation about Y by -psi.

    Reference: Hapgood (1992), T4 transform.
    """
    psi = dipole_tilt_angle(dt)
    return _rot_y(-psi)


# Inverse matrices (transpose of orthonormal rotation)

def gei_to_geo_matrix(dt: datetime) -> np.ndarray:
    """Inverse of geo_to_gei_matrix."""
    return geo_to_gei_matrix(dt).T


def gse_to_gei_matrix(dt: datetime) -> np.ndarray:
    """Inverse of gei_to_gse_matrix."""
    return gei_to_gse_matrix(dt).T


def gsm_to_gse_matrix(dt: datetime) -> np.ndarray:
    """Inverse of gse_to_gsm_matrix."""
    return gse_to_gsm_matrix(dt).T


def sm_to_gsm_matrix(dt: datetime) -> np.ndarray:
    """Inverse of gsm_to_sm_matrix."""
    return gsm_to_sm_matrix(dt).T


def gsm_to_geo_matrix(dt: datetime) -> np.ndarray:
    """Inverse of geo_to_gsm_matrix."""
    return geo_to_gsm_matrix(dt).T


def geo_to_gsm_matrix(dt: datetime) -> np.ndarray:
    """
    Rotation matrix from GEO to GSM.

    Composed as: GEO -> GEI -> GSE -> GSM.

    Reference: Hapgood (1992).
    """
    R_geo_gei = geo_to_gei_matrix(dt)
    R_gei_gse = gei_to_gse_matrix(dt)
    R_gse_gsm = gse_to_gsm_matrix(dt)
    return R_gse_gsm @ R_gei_gse @ R_geo_gei


def dipole_tilt_angle(dt: datetime) -> float:
    """
    Compute the geodipole tilt angle psi in radians.

    psi = arctan2(m_x_gsm, m_z_gsm)

    Sign convention: psi > 0 in northern summer (dipole north pole tilts sunward).
    Reference: Russell (1971); Hapgood (1992).
    """
    m_geo = dipole_axis_geo(dt)
    R_geo_gsm = geo_to_gsm_matrix(dt)
    m_gsm = R_geo_gsm @ m_geo
    psi = math.atan2(m_gsm[0], m_gsm[2])
    return psi


# Convenience aliases
dipole_tilt = dipole_tilt_angle
greenwich_mean_sidereal_time = greenwich_sidereal_time


def geo_to_gse_matrix(dt: datetime) -> np.ndarray:
    """GEO -> GSE rotation matrix (chain: GEO -> GEI -> GSE)."""
    return gei_to_gse_matrix(dt) @ geo_to_gei_matrix(dt)


def geo_to_gsm(positions: np.ndarray, dt: datetime) -> np.ndarray:
    """Transform position(s) from GEO to GSM. Accepts (3,) or (N,3)."""
    return transform_vector(positions, 'GEO', 'GSM', dt)


def gsm_to_geo(positions: np.ndarray, dt: datetime) -> np.ndarray:
    """Transform position(s) from GSM to GEO. Accepts (3,) or (N,3)."""
    return transform_vector(positions, 'GSM', 'GEO', dt)


# ---------------------------------------------------------------------------
# High-level transform dispatcher
# ---------------------------------------------------------------------------

_SUPPORTED_FRAMES = {'GEO', 'GEI', 'GSE', 'GSM', 'SM'}


def _frame_to_gsm(frame: str, dt: datetime) -> np.ndarray:
    """Return rotation matrix from `frame` to GSM."""
    if frame == 'GEO':
        return geo_to_gsm_matrix(dt)
    elif frame == 'GEI':
        R_gei_gse = gei_to_gse_matrix(dt)
        R_gse_gsm = gse_to_gsm_matrix(dt)
        return R_gse_gsm @ R_gei_gse
    elif frame == 'GSE':
        return gse_to_gsm_matrix(dt)
    elif frame == 'GSM':
        return np.eye(3, dtype=np.float64)
    elif frame == 'SM':
        return gsm_to_sm_matrix(dt).T
    else:
        raise ValueError(f"Unsupported frame: {frame!r}. Supported: {_SUPPORTED_FRAMES}")


def transform_vector(
    v: np.ndarray,
    from_frame: str,
    to_frame: str,
    dt: datetime,
) -> np.ndarray:
    """
    Transform a vector (or batch of vectors) between coordinate frames.

    Supported frames: GEO, GEI, GSE, GSM, SM.

    Parameters
    ----------
    v : np.ndarray
        Shape (3,) for a single vector, or (N, 3) for a batch.
    from_frame : str
        Source frame name (case-insensitive).
    to_frame : str
        Target frame name (case-insensitive).
    dt : datetime
        UTC datetime for the transform.

    Returns
    -------
    np.ndarray
        Transformed vector(s), same shape as input.
    """
    from_frame = from_frame.upper()
    to_frame = to_frame.upper()

    if from_frame not in _SUPPORTED_FRAMES:
        raise ValueError(f"Unsupported source frame: {from_frame!r}. Supported: {_SUPPORTED_FRAMES}")
    if to_frame not in _SUPPORTED_FRAMES:
        raise ValueError(f"Unsupported target frame: {to_frame!r}. Supported: {_SUPPORTED_FRAMES}")

    if from_frame == to_frame:
        return v.copy() if isinstance(v, np.ndarray) else np.array(v)

    R_from_gsm = _frame_to_gsm(from_frame, dt)
    R_to_gsm = _frame_to_gsm(to_frame, dt)
    R = R_to_gsm.T @ R_from_gsm

    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        return R @ v
    elif v.ndim == 2:
        return (R @ v.T).T
    else:
        raise ValueError(f"Input must be shape (3,) or (N, 3), got {v.shape}")
