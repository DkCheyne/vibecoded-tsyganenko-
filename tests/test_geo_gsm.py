"""
Tests for src/coords/geo_gsm.py

Spot-check values are sanity checks (orthogonality, round-trip, sign of tilt)
rather than against a specific published table, because the simplified
Hapgood (1992) implementation is an approximation.

For full-precision validation against published test vectors, use a library
such as SpacePy with proper ephemeris.
"""
import math
import numpy as np
import pytest

from src.coords.geo_gsm import (
    _DIPOLE_COLAT_RAD,
    _DIPOLE_ELON_RAD,
    _DIPOLE_COLAT_DEG,
    _DIPOLE_ELON_DEG,
    _DIPOLE_AXIS_GEO,
    dipole_tilt,
    geo_to_gsm_matrix,
    gsm_to_geo_matrix,
    geo_to_gsm,
    gsm_to_geo,
)


# ── Constants sanity ──────────────────────────────────────────────────────────

def test_dipole_colat_rad_defined():
    """_DIPOLE_COLAT_RAD must be defined and close to 9.41 degrees."""
    assert _DIPOLE_COLAT_RAD == pytest.approx(math.radians(9.41), rel=1e-6)


def test_dipole_elon_rad_defined():
    """_DIPOLE_ELON_RAD must be defined and close to 287.37 degrees."""
    assert _DIPOLE_ELON_RAD == pytest.approx(math.radians(287.37), rel=1e-6)


def test_dipole_colat_deg_value():
    assert _DIPOLE_COLAT_DEG == pytest.approx(9.41, rel=1e-6)


def test_dipole_elon_deg_value():
    assert _DIPOLE_ELON_DEG == pytest.approx(287.37, rel=1e-6)


def test_dipole_axis_geo_unit_vector():
    """Dipole axis in GEO must be a unit vector."""
    norm = np.linalg.norm(_DIPOLE_AXIS_GEO)
    assert norm == pytest.approx(1.0, abs=1e-12)


def test_dipole_axis_geo_z_positive():
    """Dipole north pole is in the northern hemisphere (z > 0)."""
    assert _DIPOLE_AXIS_GEO[2] > 0.0


# ── dipole_tilt ───────────────────────────────────────────────────────────────

def test_dipole_tilt_returns_float():
    psi = dipole_tilt(gst_rad=0.0, sun_lon_rad=0.0)
    assert isinstance(psi, float)


def test_dipole_tilt_range():
    """Tilt must be in [-π/2, π/2]."""
    for gst in np.linspace(0, 2 * math.pi, 12):
        for sun_lon in np.linspace(0, 2 * math.pi, 12):
            psi = dipole_tilt(gst, sun_lon)
            assert -math.pi / 2 <= psi <= math.pi / 2


def test_dipole_tilt_sign_convention():
    """
    At northern summer solstice (sun_lon ≈ π/2 ecliptic) the dipole north
    pole tilts toward the Sun → positive tilt.  This is a qualitative check.
    """
    # GST=0, sun at ecliptic longitude π/2 (approximate summer solstice)
    psi_summer = dipole_tilt(gst_rad=0.0, sun_lon_rad=math.pi / 2)
    psi_winter = dipole_tilt(gst_rad=0.0, sun_lon_rad=3 * math.pi / 2)
    # Summer and winter tilts should have opposite signs
    assert psi_summer * psi_winter < 0 or abs(psi_summer) < 1e-10


# ── Rotation matrix properties ────────────────────────────────────────────────

@pytest.mark.parametrize("gst,sun_lon", [
    (0.0, 0.0),
    (1.0, 1.5),
    (3.14, 4.71),
])
def test_geo_to_gsm_matrix_orthogonal(gst, sun_lon):
    """GEO→GSM rotation matrix must be orthogonal (R R^T = I)."""
    R = geo_to_gsm_matrix(gst, sun_lon)
    assert R.shape == (3, 3)
    product = R @ R.T
    np.testing.assert_allclose(product, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("gst,sun_lon", [
    (0.0, 0.0),
    (1.0, 1.5),
    (3.14, 4.71),
])
def test_geo_to_gsm_matrix_det_one(gst, sun_lon):
    """Rotation matrix must have determinant +1."""
    R = geo_to_gsm_matrix(gst, sun_lon)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_gsm_to_geo_is_transpose():
    """gsm_to_geo_matrix must equal the transpose of geo_to_gsm_matrix."""
    gst, sun_lon = 1.23, 2.34
    R_fwd = geo_to_gsm_matrix(gst, sun_lon)
    R_inv = gsm_to_geo_matrix(gst, sun_lon)
    np.testing.assert_allclose(R_inv, R_fwd.T, atol=1e-14)


# ── Round-trip transforms ─────────────────────────────────────────────────────

def test_geo_gsm_round_trip_single():
    """geo_to_gsm followed by gsm_to_geo must recover the original vector."""
    gst, sun_lon = 0.5, 1.0
    r_geo = np.array([3.0, 1.0, -2.0], dtype=np.float64)
    r_gsm = geo_to_gsm(r_geo, gst, sun_lon)
    r_geo_back = gsm_to_geo(r_gsm, gst, sun_lon)
    np.testing.assert_allclose(r_geo_back, r_geo, atol=1e-12)


def test_geo_gsm_round_trip_batch():
    """Round-trip must work for a batch of position vectors."""
    gst, sun_lon = 2.1, 0.8
    rng = np.random.default_rng(42)
    r_geo = rng.standard_normal((50, 3))
    r_gsm = geo_to_gsm(r_geo, gst, sun_lon)
    r_geo_back = gsm_to_geo(r_gsm, gst, sun_lon)
    np.testing.assert_allclose(r_geo_back, r_geo, atol=1e-12)


def test_geo_gsm_preserves_norm():
    """Rotation must preserve vector magnitude."""
    gst, sun_lon = 0.3, 2.7
    r_geo = np.array([5.0, -3.0, 2.0], dtype=np.float64)
    r_gsm = geo_to_gsm(r_geo, gst, sun_lon)
    assert np.linalg.norm(r_gsm) == pytest.approx(np.linalg.norm(r_geo), rel=1e-12)
