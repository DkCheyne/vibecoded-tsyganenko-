"""
src/coords/geo_gsm.py
---------------------
Coordinate transforms between GEO (Geographic/Geocentric) and GSM
(Geocentric Solar Magnetospheric) frames.

The transform chain is:
    GEO → GSE → GSM

following the conventions of Hapgood (1992) and Russell (1971).

Dipole axis constants (IGRF-13, epoch 2020.0)
----------------------------------------------
Alken et al. (2021), Table 2 / IGRF-13 coefficient file:
  Dipole colatitude  θ_d ≈  9.41°  (from geographic north pole)
  Dipole east longitude λ_d ≈ 287.37°

These are derived from the degree-1 Gauss coefficients g₁⁰, g₁¹, h₁¹
of IGRF-13 at epoch 2020.0.  The values here are the rounded published
figures; for full precision load the coefficient file via tools/download_igrf.py.

Reference
---------
Alken, P., et al. (2021). International Geomagnetic Reference Field:
    the thirteenth generation. Earth, Planets and Space, 73, 49.
    https://doi.org/10.1186/s40623-020-01288-x

Hapgood, M. A. (1992). Space physics coordinate transformations:
    A user guide. Planet. Space Sci., 40(5), 711–717.

Russell, C. T. (1971). Geophysical coordinate transformations.
    Cosmic Electrodyn., 2, 184–196.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np

# ---------------------------------------------------------------------------
# IGRF-13 dipole axis constants (epoch 2020.0)
# Source: Alken et al. (2021), Table 2; rounded published values.
# Colatitude: angle from geographic north pole to dipole north pole.
# East longitude: geographic east longitude of dipole north pole.
# ---------------------------------------------------------------------------
_DIPOLE_COLAT_DEG: float = 9.41    # degrees
_DIPOLE_ELON_DEG: float = 287.37   # degrees east

_DIPOLE_COLAT_RAD: float = math.radians(_DIPOLE_COLAT_DEG)
_DIPOLE_ELON_RAD: float = math.radians(_DIPOLE_ELON_DEG)

# Cartesian unit vector of the dipole axis in GEO (geographic) frame.
# The dipole north pole is at colatitude θ_d, east longitude λ_d.
#   x_d = sin(θ_d) cos(λ_d)
#   y_d = sin(θ_d) sin(λ_d)
#   z_d = cos(θ_d)
_DIPOLE_AXIS_GEO: np.ndarray = np.array([
    math.sin(_DIPOLE_COLAT_RAD) * math.cos(_DIPOLE_ELON_RAD),
    math.sin(_DIPOLE_COLAT_RAD) * math.sin(_DIPOLE_ELON_RAD),
    math.cos(_DIPOLE_COLAT_RAD),
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Helper: rotation matrix about Z axis by angle φ (right-hand rule)
# ---------------------------------------------------------------------------
def _rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([
        [ c,  s, 0.0],
        [-s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Helper: rotation matrix about X axis by angle θ
# ---------------------------------------------------------------------------
def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0,  c,   s ],
        [0.0, -s,   c ],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Dipole tilt angle ψ
# ---------------------------------------------------------------------------

def dipole_tilt(
    gst_rad: float,
    sun_lon_rad: float,
) -> float:
    """
    Compute the dipole tilt angle ψ (radians) — the angle between the
    geomagnetic dipole axis and the GSM Z-axis (which lies in the plane
    containing the dipole axis and the Earth–Sun direction).

    This is a simplified analytic approximation following Hapgood (1992).

    Parameters
    ----------
    gst_rad : float
        Greenwich Sidereal Time in radians.
    sun_lon_rad : float
        Ecliptic longitude of the Sun in radians (approximate).

    Returns
    -------
    float
        Dipole tilt angle ψ in radians.  Positive when the dipole north
        pole tilts toward the Sun (northern summer solstice).

    References
    ----------
    Hapgood (1992), Eq. (3)–(5); Russell (1971).
    """
    # Geographic longitude of the dipole north pole in the rotating Earth frame
    dipole_geo_lon = gst_rad + _DIPOLE_ELON_RAD

    # The GSM X-axis points toward the Sun; the GSM Z-axis is in the plane
    # of the dipole axis and the Sun direction.
    # Tilt ψ = arcsin(sin θ_d · sin(dipole_geo_lon − sun_lon))
    # (Hapgood 1992, simplified form)
    sin_psi = (
        math.sin(_DIPOLE_COLAT_RAD)
        * math.sin(dipole_geo_lon - sun_lon_rad)
    )
    return math.asin(max(-1.0, min(1.0, sin_psi)))


# ---------------------------------------------------------------------------
# GEO → GSM rotation matrix
# ---------------------------------------------------------------------------

def geo_to_gsm_matrix(
    gst_rad: float,
    sun_lon_rad: float,
) -> np.ndarray:
    """
    Return the 3×3 rotation matrix **R** such that

        r_GSM = R @ r_GEO

    following the Hapgood (1992) transform chain:
        GEO → GEI (rotate by GST about Z)
        GEI → GSE (rotate ecliptic obliquity about X, then Sun longitude about Z)
        GSE → GSM (rotate by dipole tilt ψ about Y)

    This is a *simplified* implementation that captures the dominant
    rotation terms.  For full precision (sub-arcsecond), use a library
    such as SpacePy or AstroPy with proper ephemeris.

    Parameters
    ----------
    gst_rad : float
        Greenwich Sidereal Time in radians.
    sun_lon_rad : float
        Apparent ecliptic longitude of the Sun in radians.

    Returns
    -------
    np.ndarray, shape (3, 3)
        Rotation matrix from GEO to GSM.

    References
    ----------
    Hapgood (1992), Eqs. (1)–(5).
    """
    # Step 1: GEO → GEI  (rotate by GST about Z)
    R_geo_gei = _rot_z(gst_rad)

    # Step 2: GEI → GSE
    # Obliquity of the ecliptic ε ≈ 23.439° (J2000 mean value)
    epsilon = math.radians(23.439)
    R_gei_gse = _rot_z(sun_lon_rad) @ _rot_x(epsilon)

    # Step 3: GSE → GSM  (rotate by dipole tilt ψ about Y)
    psi = dipole_tilt(gst_rad, sun_lon_rad)
    c, s = math.cos(psi), math.sin(psi)
    R_gse_gsm = np.array([
        [ c, 0.0, -s],
        [0.0, 1.0, 0.0],
        [ s, 0.0,  c],
    ], dtype=np.float64)

    return R_gse_gsm @ R_gei_gse @ R_geo_gei


def gsm_to_geo_matrix(
    gst_rad: float,
    sun_lon_rad: float,
) -> np.ndarray:
    """
    Return the 3×3 rotation matrix from GSM to GEO (transpose of
    :func:`geo_to_gsm_matrix`).

    Parameters
    ----------
    gst_rad : float
        Greenwich Sidereal Time in radians.
    sun_lon_rad : float
        Apparent ecliptic longitude of the Sun in radians.

    Returns
    -------
    np.ndarray, shape (3, 3)
    """
    return geo_to_gsm_matrix(gst_rad, sun_lon_rad).T


# ---------------------------------------------------------------------------
# Convenience: transform arrays of position vectors
# ---------------------------------------------------------------------------

def geo_to_gsm(
    positions_geo: np.ndarray,
    gst_rad: float,
    sun_lon_rad: float,
) -> np.ndarray:
    """
    Transform an array of position vectors from GEO to GSM.

    Parameters
    ----------
    positions_geo : np.ndarray, shape (..., 3)
        Position vectors in GEO frame (Earth radii).
    gst_rad : float
        Greenwich Sidereal Time in radians.
    sun_lon_rad : float
        Apparent ecliptic longitude of the Sun in radians.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Position vectors in GSM frame (Earth radii).
    """
    R = geo_to_gsm_matrix(gst_rad, sun_lon_rad)
    return positions_geo @ R.T


def gsm_to_geo(
    positions_gsm: np.ndarray,
    gst_rad: float,
    sun_lon_rad: float,
) -> np.ndarray:
    """
    Transform an array of position vectors from GSM to GEO.

    Parameters
    ----------
    positions_gsm : np.ndarray, shape (..., 3)
        Position vectors in GSM frame (Earth radii).
    gst_rad : float
        Greenwich Sidereal Time in radians.
    sun_lon_rad : float
        Apparent ecliptic longitude of the Sun in radians.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Position vectors in GEO frame (Earth radii).
    """
    R = gsm_to_geo_matrix(gst_rad, sun_lon_rad)
    return positions_gsm @ R.T
