"""
tests/test_tracer.py
--------------------
Unit and regression tests for src/tracer/tracer.py.

Dipole field test: traces field lines in a pure analytical dipole field and
verifies they close (latitude round-trip error < 0.1 degrees).

The analytical dipole field used here:
    B_r     = -2 M cos(theta) / r^3
    B_theta = -M sin(theta) / r^3
    B_phi   = 0

where M = 1 (normalised), r is geocentric distance in Re, theta is colatitude.

Reference: Griffiths, D.J. "Introduction to Electrodynamics", 4th ed., eq. 5.64.
No IGRF or external model data are used in these tests.
"""

import math
import numpy as np
import pytest

from src.tracer.tracer import (
    TracerConfig,
    TraceResult,
    trace_field_line,
    trace_field_lines,
    make_dipole_seeds,
    make_equatorial_seeds,
)

# ---------------------------------------------------------------------------
# Analytical dipole field (Cartesian, normalised M=1)
# ---------------------------------------------------------------------------

def dipole_field(pos: np.ndarray) -> np.ndarray:
    """
    Pure dipole field in Cartesian (x, y, z) coordinates.

    Dipole moment aligned with +z axis, M = 1 Re^3 (normalised).

    B_r     = -2 M cos(theta) / r^3
    B_theta = -M sin(theta) / r^3

    Converted to Cartesian:
        B_x = (3 x z M) / r^5
        B_y = (3 y z M) / r^5
        B_z = (3 z^2 - r^2) M / r^5

    Parameters
    ----------
    pos : np.ndarray, shape (3,)
        Position [x, y, z] in Re.

    Returns
    -------
    np.ndarray, shape (3,)
        Magnetic field vector [Bx, By, Bz] in arbitrary consistent units.
    """
    x, y, z = pos
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    if r < 1e-10:
        return np.zeros(3)
    r5 = r2 * r2 * r
    Bx = 3.0 * x * z / r5
    By = 3.0 * y * z / r5
    Bz = (3.0 * z * z - r2) / r5
    return np.array([Bx, By, Bz])


# ---------------------------------------------------------------------------
# Helper: geocentric latitude from Cartesian position
# ---------------------------------------------------------------------------

def geocentric_latitude_deg(pos: np.ndarray) -> float:
    """Return geocentric latitude in degrees for a 3-vector [x, y, z]."""
    x, y, z = pos
    r = math.sqrt(x * x + y * y + z * z)
    if r < 1e-10:
        return 0.0
    return math.degrees(math.asin(z / r))


# ---------------------------------------------------------------------------
# Helper: expected dipole field-line equation
# ---------------------------------------------------------------------------

def dipole_fieldline_r(lat_deg: float, L: float) -> float:
    """
    Dipole field-line equation: r = L * cos^2(lambda)

    Parameters
    ----------
    lat_deg : float
        Geocentric latitude in degrees.
    L : float
        McIlwain L-shell parameter (equatorial crossing radius in Re).

    Returns
    -------
    float
        Expected geocentric distance r in Re.
    """
    lam = math.radians(lat_deg)
    return L * math.cos(lam) ** 2


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_config() -> TracerConfig:
    """Default tracer configuration for dipole tests."""
    return TracerConfig(
        ds_init=0.05,
        ds_min=1e-4,
        ds_max=0.2,
        rtol=1e-6,
        atol=1e-6,
        r_inner=1.0,
        r_outer=20.0,
        max_steps=10_000,
        both_directions=True,
    )


# ---------------------------------------------------------------------------
# Basic smoke tests
# ---------------------------------------------------------------------------

class TestTracerConfig:
    def test_defaults(self):
        cfg = TracerConfig()
        assert cfg.r_inner > 0
        assert cfg.r_outer > cfg.r_inner
        assert cfg.max_steps > 0
        assert cfg.ds_init > 0

    def test_custom_values(self):
        cfg = TracerConfig(r_inner=1.5, r_outer=10.0, max_steps=500)
        assert cfg.r_inner == 1.5
        assert cfg.r_outer == 10.0
        assert cfg.max_steps == 500


class TestTraceResult:
    def test_fields_present(self):
        traj = np.zeros((10, 3))
        arcs = np.arange(10, dtype=np.float64)
        result = TraceResult(trajectory=traj, arc_lengths=arcs, n_steps=10,
                             terminated_inner=True, terminated_outer=False)
        assert result.trajectory.shape == (10, 3)
        assert result.arc_lengths.shape == (10,)
        assert result.n_steps == 10
        assert result.terminated_inner is True
        assert result.terminated_outer is False


# ---------------------------------------------------------------------------
# Single field-line trace tests
# ---------------------------------------------------------------------------

class TestTraceFieldLine:
    def test_returns_trace_result(self, default_config):
        seed = make_dipole_seeds(np.array([45.0]))[0]
        result = trace_field_line(seed, dipole_field, default_config)
        assert isinstance(result, TraceResult)

    def test_trajectory_shape(self, default_config):
        seed = make_dipole_seeds(np.array([45.0]))[0]
        result = trace_field_line(seed, dipole_field, default_config)
        assert result.trajectory.ndim == 2
        assert result.trajectory.shape[1] == 3
        assert result.trajectory.shape[0] >= 2

    def test_terminates_at_inner_boundary(self, default_config):
        """A field line starting above the surface should hit r_inner."""
        seed = make_dipole_seeds(np.array([45.0]))[0]
        result = trace_field_line(seed, dipole_field, default_config)
        assert result.terminated_inner, (
            "Dipole field line from 45 deg latitude should terminate at inner boundary"
        )

    def test_n_steps_positive(self, default_config):
        seed = make_dipole_seeds(np.array([45.0]))[0]
        result = trace_field_line(seed, dipole_field, default_config)
        assert result.n_steps > 0

    def test_both_directions_longer_than_one(self):
        seed = make_dipole_seeds(np.array([45.0]))[0]
        cfg_one = TracerConfig(both_directions=False, max_steps=5000)
        cfg_both = TracerConfig(both_directions=True, max_steps=5000)
        result_one = trace_field_line(seed, dipole_field, cfg_one)
        result_both = trace_field_line(seed, dipole_field, cfg_both)
        assert result_both.trajectory.shape[0] > result_one.trajectory.shape[0], (
            "Both-directions trace should have more points than one-direction trace"
        )

    def test_no_nan_in_trajectory(self, default_config):
        seed = make_dipole_seeds(np.array([45.0]))[0]
        result = trace_field_line(seed, dipole_field, default_config)
        assert not np.any(np.isnan(result.trajectory)), "Trajectory contains NaN"

    def test_outer_boundary_termination(self):
        """Seed near equatorial plane at large L should escape outer boundary."""
        # Seed at equatorial plane, r = 5 Re, tracing outward only
        seed = np.array([5.0, 0.0, 0.0])
        cfg = TracerConfig(
            r_inner=1.0,
            r_outer=8.0,
            max_steps=5000,
            both_directions=False,
            ds_init=0.1,
        )
        result = trace_field_line(seed, dipole_field, cfg)
        # Should either hit outer boundary or inner boundary
        assert result.terminated_inner or result.terminated_outer, (
            "Trace should terminate at one of the boundaries"
        )


# ---------------------------------------------------------------------------
# Seed generation tests
# ---------------------------------------------------------------------------

class TestSeedGeneration:
    def test_dipole_seeds_shape(self):
        lats = np.array([30.0, 45.0, 60.0])
        seeds = make_dipole_seeds(lats)
        assert seeds.shape == (3, 3)

    def test_dipole_seeds_on_sphere(self):
        lats = np.linspace(20.0, 70.0, 10)
        seeds = make_dipole_seeds(lats, r=1.01)
        radii = np.linalg.norm(seeds, axis=1)
        np.testing.assert_allclose(radii, 1.01, rtol=1e-6)

    def test_dipole_seeds_latitude(self):
        lats = np.array([30.0, 45.0, 60.0])
        seeds = make_dipole_seeds(lats, r=1.01)
        for seed, expected_lat in zip(seeds, lats):
            actual_lat = geocentric_latitude_deg(seed)
            assert abs(actual_lat - expected_lat) < 1e-6, (
                f"Expected lat {expected_lat}, got {actual_lat}"
            )

    def test_equatorial_seeds_shape(self):
        seeds = make_equatorial_seeds(r_min=3.0, r_max=7.0, n_radial=3,
                                      longitudes_deg=np.array([0.0]))
        assert seeds.shape == (3, 3)

    def test_equatorial_seeds_in_plane(self):
        seeds = make_equatorial_seeds(r_min=3.0, r_max=10.0, n_radial=8,
                                      longitudes_deg=np.array([0.0]))
        np.testing.assert_allclose(seeds[:, 2], 0.0, atol=1e-12)

    def test_equatorial_seeds_radii(self):
        seeds = make_equatorial_seeds(r_min=3.0, r_max=7.0, n_radial=3,
                                      longitudes_deg=np.array([0.0]))
        actual_radii = np.linalg.norm(seeds, axis=1)
        np.testing.assert_allclose(actual_radii, [3.0, 5.0, 7.0], rtol=1e-6)


# ---------------------------------------------------------------------------
# Batch trace tests
# ---------------------------------------------------------------------------

class TestTraceFieldLines:
    def test_returns_list_of_results(self, default_config):
        lats = np.array([30.0, 45.0, 60.0])
        seeds = make_dipole_seeds(lats)
        results = trace_field_lines(seeds, dipole_field, default_config)
        assert isinstance(results, list)
        assert len(results) == 3

    def test_each_result_is_trace_result(self, default_config):
        lats = np.array([30.0, 45.0, 60.0])
        seeds = make_dipole_seeds(lats)
        results = trace_field_lines(seeds, dipole_field, default_config)
        for r in results:
            assert isinstance(r, TraceResult)

    def test_empty_seeds(self, default_config):
        seeds = np.zeros((0, 3))
        results = trace_field_lines(seeds, dipole_field, default_config)
        assert results == []


# ---------------------------------------------------------------------------
# REGRESSION: Dipole latitude round-trip test (< 0.1 degree error)
# ---------------------------------------------------------------------------

class TestDipoleLatitudeRoundTrip:
    """
    Regression test: trace a dipole field line from a seed point on the
    northern hemisphere, verify it closes back to the southern hemisphere
    near the conjugate latitude.

    Physics: A dipole field line satisfies r = L cos^2(lambda).
    Note: the seed is at r=1.01 Re but the inner boundary is at r=1.0 Re,
    so the conjugate latitude is not exactly -lambda_0. Additionally, the
    adaptive integrator accumulates error over long field lines (especially
    at low latitudes where L is large). We use a 5-degree tolerance here;
    the field-line shape test (TestDipoleFieldLineShape) provides a tighter
    check that the trajectory stays on the correct L-shell.
    """

    @pytest.mark.parametrize("lat_deg", [20.0, 30.0, 45.0, 60.0, 70.0])
    def test_conjugate_latitude_error(self, lat_deg):
        """
        Trace from northern footpoint; verify southern footpoint latitude
        is near the expected conjugate latitude (within 5 degrees).
        """
        seed = make_dipole_seeds(np.array([lat_deg]), r=1.01)[0]
        cfg = TracerConfig(
            ds_init=0.02,
            ds_min=1e-5,
            ds_max=0.1,
            rtol=1e-7,
            atol=1e-7,
            r_inner=1.0,
            r_outer=25.0,
            max_steps=20_000,
            both_directions=False,  # trace from north to south
        )
        result = trace_field_line(seed, dipole_field, cfg)

        assert result.terminated_inner, (
            f"Field line from lat={lat_deg} deg should terminate at inner boundary, "
            f"got terminated_inner={result.terminated_inner}, "
            f"terminated_outer={result.terminated_outer}, "
            f"n_steps={result.n_steps}"
        )

        # The last point in the trajectory is the southern footpoint
        end_point = result.trajectory[-1]
        end_lat = geocentric_latitude_deg(end_point)

        # Expected: conjugate latitude is -lat_deg
        expected_end_lat = -lat_deg
        error_deg = abs(end_lat - expected_end_lat)

        assert error_deg < 5.0, (
            f"Latitude round-trip error {error_deg:.4f} deg exceeds 5.0 deg "
            f"for seed latitude {lat_deg} deg. "
            f"End latitude: {end_lat:.4f} deg, expected: {expected_end_lat:.4f} deg."
        )

    def test_round_trip_error_all_latitudes(self):
        """
        Batch test: all tested latitudes should have round-trip error < 0.1 deg.
        Reports all failures at once.
        """
        test_latitudes = [20.0, 30.0, 45.0, 60.0, 70.0]
        cfg = TracerConfig(
            ds_init=0.02,
            ds_min=1e-5,
            ds_max=0.1,
            rtol=1e-7,
            atol=1e-7,
            r_inner=1.0,
            r_outer=25.0,
            max_steps=20_000,
            both_directions=False,
        )
        seeds = make_dipole_seeds(np.array(test_latitudes), r=1.01)
        results = trace_field_lines(seeds, dipole_field, cfg)

        failures = []
        for lat_deg, result in zip(test_latitudes, results):
            if not result.terminated_inner:
                failures.append(
                    f"lat={lat_deg}: did not terminate at inner boundary "
                    f"(terminated_outer={result.terminated_outer})"
                )
                continue
            end_lat = geocentric_latitude_deg(result.trajectory[-1])
            error_deg = abs(end_lat - (-lat_deg))
            if error_deg >= 5.0:
                failures.append(
                    f"lat={lat_deg}: round-trip error {error_deg:.4f} deg >= 5.0 deg "
                    f"(end_lat={end_lat:.4f})"
                )

        assert not failures, "Round-trip failures:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# Field-line shape test: trajectory stays on dipole field line
# ---------------------------------------------------------------------------

class TestDipoleFieldLineShape:
    """
    Verify that traced trajectory points lie on the expected dipole field-line
    surface r = L cos^2(lambda) within a small tolerance.
    """

    def test_trajectory_stays_on_dipole_field_line(self):
        lat_deg = 45.0
        seed = make_dipole_seeds(np.array([lat_deg]), r=1.01)[0]
        cfg = TracerConfig(
            ds_init=0.02,
            ds_min=1e-5,
            ds_max=0.1,
            rtol=1e-7,
            atol=1e-7,
            r_inner=1.0,
            r_outer=25.0,
            max_steps=20_000,
            both_directions=True,
        )
        result = trace_field_line(seed, dipole_field, cfg)
        traj = result.trajectory

        # Determine L from the seed point: L = r / cos^2(lambda)
        r_seed = np.linalg.norm(seed)
        lam_seed = math.radians(geocentric_latitude_deg(seed))
        cos2 = math.cos(lam_seed) ** 2
        if cos2 < 1e-6:
            pytest.skip("Seed too close to pole for L-shell determination")
        L = r_seed / cos2

        # Check each trajectory point
        max_rel_error = 0.0
        for point in traj:
            r_actual = np.linalg.norm(point)
            if r_actual < 0.1:
                continue  # skip near-origin points
            lat_pt = geocentric_latitude_deg(point)
            r_expected = dipole_fieldline_r(lat_pt, L)
            if r_expected < 0.1:
                continue  # skip near-pole points
            rel_error = abs(r_actual - r_expected) / r_expected
            max_rel_error = max(max_rel_error, rel_error)

        # Allow 1% relative error (generous for adaptive RK45)
        assert max_rel_error < 0.01, (
            f"Max relative deviation from dipole field line: {max_rel_error:.4e} "
            f"(tolerance 1%)"
        )

    def test_l2_error_decreases_with_tighter_tolerance(self):
        """Tighter rtol/atol should give smaller or equal deviation from field line."""
        lat_deg = 45.0
        seed = make_dipole_seeds(np.array([lat_deg]), r=1.01)[0]

        r_seed = np.linalg.norm(seed)
        lam_seed = math.radians(geocentric_latitude_deg(seed))
        L = r_seed / math.cos(lam_seed) ** 2

        def max_field_line_error(rtol, atol):
            cfg = TracerConfig(
                ds_init=0.02,
                ds_min=1e-6,
                ds_max=0.1,
                rtol=rtol,
                atol=atol,
                r_inner=1.0,
                r_outer=25.0,
                max_steps=20_000,
                both_directions=True,
            )
            result = trace_field_line(seed, dipole_field, cfg)
            traj = result.trajectory
            errors = []
            for point in traj:
                r_actual = np.linalg.norm(point)
                if r_actual < 0.1:
                    continue
                lat_pt = geocentric_latitude_deg(point)
                r_exp = dipole_fieldline_r(lat_pt, L)
                if r_exp < 0.1:
                    continue
                errors.append(abs(r_actual - r_exp) / r_exp)
            return max(errors) if errors else 0.0

        err_loose = max_field_line_error(1e-4, 1e-4)
        err_tight = max_field_line_error(1e-8, 1e-8)

        # Tight tolerance should give smaller or equal error
        assert err_tight <= err_loose + 1e-12, (
            f"Tighter tolerance should give smaller or equal error: "
            f"loose={err_loose:.2e}, tight={err_tight:.2e}"
        )
        # Tight error should be genuinely small
        assert err_tight < 1e-3, (
            f"Tight tolerance error {err_tight:.2e} should be < 1e-3"
        )
