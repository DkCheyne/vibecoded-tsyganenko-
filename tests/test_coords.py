"""
Tests for src/coords/transforms.py

Reference values and sign conventions follow:
  Hapgood (1992) Space Sci. Rev. 61, 1-2.
  Russell (1971) Cosmic Electrodynamics 2, 184-196.
"""

import numpy as np
import pytest
from datetime import datetime, timezone

from src.coords.transforms import (
    datetime_to_mjd2000,
    sun_direction_gei,
    dipole_axis_geo,
    greenwich_mean_sidereal_time,
    geo_to_gse_matrix,
    gse_to_gsm_matrix,
    geo_to_gsm_matrix,
    dipole_tilt,
    geo_to_gsm,
    gsm_to_geo,
)


# ---------------------------------------------------------------------------
# datetime_to_mjd2000
# ---------------------------------------------------------------------------

class TestDatetimeToMjd2000:
    def test_j2000_epoch(self):
        """J2000.0 = 2000-01-01 12:00:00 UTC -> MJD2000 = 0."""
        dt = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        assert abs(datetime_to_mjd2000(dt)) < 1e-9

    def test_one_day_after(self):
        dt = datetime(2000, 1, 2, 12, 0, 0, tzinfo=timezone.utc)
        assert abs(datetime_to_mjd2000(dt) - 1.0) < 1e-9

    def test_naive_treated_as_utc(self):
        dt_naive = datetime(2000, 1, 1, 12, 0, 0)
        assert abs(datetime_to_mjd2000(dt_naive)) < 1e-9


# ---------------------------------------------------------------------------
# sun_direction_gei
# ---------------------------------------------------------------------------

class TestSunDirectionGei:
    def test_unit_vector(self):
        dt = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        s = sun_direction_gei(dt)
        assert abs(np.linalg.norm(s) - 1.0) < 1e-10

    def test_march_equinox_x_dominant(self):
        """Near March equinox, Sun is near vernal equinox -> X large in GEI."""
        dt = datetime(2000, 3, 20, 12, 0, 0, tzinfo=timezone.utc)
        s = sun_direction_gei(dt)
        assert s[0] > 0.9, f"Expected X > 0.9 near March equinox, got {s[0]:.3f}"

    def test_june_solstice_z_positive(self):
        """Near June solstice, Sun is at max ecliptic latitude -> Z > 0 in GEI."""
        dt = datetime(2000, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        s = sun_direction_gei(dt)
        assert s[2] > 0.3, f"Expected Z > 0.3 near June solstice, got {s[2]:.3f}"


# ---------------------------------------------------------------------------
# dipole_axis_geo
# ---------------------------------------------------------------------------

class TestDipoleAxisGeo:
    def test_unit_vector(self):
        dt = datetime(2020, 1, 1, tzinfo=timezone.utc)
        d = dipole_axis_geo(dt)
        assert abs(np.linalg.norm(d) - 1.0) < 1e-10

    def test_z_positive(self):
        """Dipole north pole is in northern hemisphere -> Z_GEO > 0."""
        dt = datetime(2020, 1, 1, tzinfo=timezone.utc)
        d = dipole_axis_geo(dt)
        assert d[2] > 0.9, f"Expected Z_GEO > 0.9, got {d[2]:.4f}"

    def test_colatitude_approx(self):
        """
        IGRF-13 2020.0 dipole colatitude ~ 9.7 deg (pole at ~80.3 N).
        """
        dt = datetime(2020, 1, 1, tzinfo=timezone.utc)
        d = dipole_axis_geo(dt)
        colat_deg = np.degrees(np.arccos(d[2]))
        assert abs(colat_deg - 9.7) < 0.5, f"Expected colatitude ~9.7 deg, got {colat_deg:.2f} deg"


# ---------------------------------------------------------------------------
# Rotation matrices: orthogonality
# ---------------------------------------------------------------------------

class TestRotationMatrices:
    def test_geo_to_gse_orthogonal(self):
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        R = geo_to_gse_matrix(dt)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_gse_to_gsm_orthogonal(self):
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        R = gse_to_gsm_matrix(dt)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_geo_to_gsm_orthogonal(self):
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        R = geo_to_gsm_matrix(dt)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_geo_to_gsm_det_one(self):
        """Rotation matrix must have determinant +1."""
        dt = datetime(2020, 3, 20, 6, 0, 0, tzinfo=timezone.utc)
        R = geo_to_gsm_matrix(dt)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12

    def test_roundtrip_geo_gsm(self):
        """geo_to_gsm followed by gsm_to_geo should recover original."""
        dt = datetime(2020, 9, 23, 0, 0, 0, tzinfo=timezone.utc)
        pts = np.array([[3.0, 1.0, -2.0],
                        [0.0, 5.0,  1.0]])
        pts_gsm = geo_to_gsm(pts, dt)
        pts_back = gsm_to_geo(pts_gsm, dt)
        assert np.allclose(pts_back, pts, atol=1e-12)

    def test_gse_x_is_sun_direction(self):
        """GSE X axis should point toward the Sun."""
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        s_gei = sun_direction_gei(dt)
        R = geo_to_gse_matrix(dt)
        # GSE X in GEI is the first row of R_gei_gse
        # But geo_to_gse goes GEO->GEI->GSE. Sun in GSE should be (1,0,0).
        # Transform sun from GEI to GSE directly via the gei_to_gse part:
        from src.coords.transforms import gei_to_gse_matrix
        R_gei_gse = gei_to_gse_matrix(dt)
        s_gse = R_gei_gse @ s_gei
        assert abs(s_gse[0] - 1.0) < 1e-6, f"GSE X of Sun: {s_gse[0]:.6f}"
        assert abs(s_gse[1]) < 1e-6, f"GSE Y of Sun: {s_gse[1]:.6f}"
        assert abs(s_gse[2]) < 1e-6, f"GSE Z of Sun: {s_gse[2]:.6f}"

    def test_dipole_y_zero_in_gsm(self):
        """In GSM, dipole axis Y component should be zero."""
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        m_geo = dipole_axis_geo(dt)
        R = geo_to_gsm_matrix(dt)
        m_gsm = R @ m_geo
        assert abs(m_gsm[1]) < 1e-10, f"Dipole Y in GSM: {m_gsm[1]:.6e}"
        assert m_gsm[2] > 0, "Dipole Z in GSM should be positive"


# ---------------------------------------------------------------------------
# Dipole tilt angle psi -- sign convention tests
# ---------------------------------------------------------------------------

class TestDipoleTilt:
    def test_tilt_is_float(self):
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        psi = dipole_tilt(dt)
        assert isinstance(psi, float)

    def test_tilt_range(self):
        """Tilt angle must be in [-pi/2, pi/2]."""
        for month in [1, 3, 6, 9, 12]:
            dt = datetime(2020, month, 15, 12, 0, 0, tzinfo=timezone.utc)
            psi = dipole_tilt(dt)
            assert -np.pi / 2 <= psi <= np.pi / 2, \
                f"Tilt out of range for month {month}: {np.degrees(psi):.2f} deg"

    def test_tilt_positive_at_june_solstice(self):
        """
        At June solstice, dipole north pole tilts sunward -> psi > 0.
        Reference: Hapgood (1992), sign convention.
        """
        dt = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        psi_deg = np.degrees(dipole_tilt(dt))
        assert psi_deg > 15.0, \
            f"Expected psi > 15 deg at June solstice, got {psi_deg:.2f} deg"

    def test_tilt_negative_at_december_solstice(self):
        """
        At December solstice, dipole tilts anti-sunward -> psi < 0.
        Reference: Hapgood (1992).
        """
        dt = datetime(2020, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        psi_deg = np.degrees(dipole_tilt(dt))
        assert psi_deg < -15.0, \
            f"Expected psi < -15 deg at December solstice, got {psi_deg:.2f} deg"

    def test_tilt_near_zero_at_equinox(self):
        """At equinoxes, |psi| should be small (< 15 deg)."""
        dt_march = datetime(2020, 3, 20, 6, 0, 0, tzinfo=timezone.utc)
        dt_sept = datetime(2020, 9, 23, 6, 0, 0, tzinfo=timezone.utc)
        for dt, name in [(dt_march, "March equinox"), (dt_sept, "September equinox")]:
            psi_deg = np.degrees(dipole_tilt(dt))
            assert abs(psi_deg) < 15.0, \
                f"Expected |psi| < 15 deg at {name}, got {psi_deg:.2f} deg"

    def test_tilt_antisymmetric_solstices(self):
        """June and December tilts should be approximately opposite."""
        dt_june = datetime(2020, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        dt_dec = datetime(2020, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        psi_june = dipole_tilt(dt_june)
        psi_dec = dipole_tilt(dt_dec)
        assert psi_june > 0 and psi_dec < 0, \
            f"Expected opposite signs: June={np.degrees(psi_june):.2f} deg, Dec={np.degrees(psi_dec):.2f} deg"
        assert abs(abs(psi_june) - abs(psi_dec)) < np.radians(10), \
            f"Magnitudes too different: June={np.degrees(psi_june):.2f} deg, Dec={np.degrees(psi_dec):.2f} deg"
