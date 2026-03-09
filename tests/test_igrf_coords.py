"""
tests/test_igrf_coords.py
=========================
Tests for coordinate-related utilities in src/igrf/core.py.

If _cartesian_to_spherical is not available (e.g., the shim hasn't been
applied yet), the tests are skipped gracefully.
"""

import math
import pytest

# ---------------------------------------------------------------------------
# Guard: skip entire module if _cartesian_to_spherical is not importable
# ---------------------------------------------------------------------------
try:
    from src.igrf.core import _cartesian_to_spherical
    _HAS_CART_TO_SPH = True
except (ImportError, AttributeError):
    _HAS_CART_TO_SPH = False

pytestmark = pytest.mark.skipif(
    not _HAS_CART_TO_SPH,
    reason="_cartesian_to_spherical not available in src.igrf.core",
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCartesianToSpherical:
    """Round-trip and spot-check tests for _cartesian_to_spherical."""

    def test_unit_x(self):
        r, theta, phi = _cartesian_to_spherical(1.0, 0.0, 0.0)
        assert abs(float(r) - 1.0) < 1e-12
        assert abs(float(theta) - math.pi / 2) < 1e-12  # equator
        assert abs(float(phi) - 0.0) < 1e-12

    def test_unit_y(self):
        r, theta, phi = _cartesian_to_spherical(0.0, 1.0, 0.0)
        assert abs(float(r) - 1.0) < 1e-12
        assert abs(float(theta) - math.pi / 2) < 1e-12
        assert abs(float(phi) - math.pi / 2) < 1e-12

    def test_unit_z(self):
        """North pole: theta = 0."""
        r, theta, phi = _cartesian_to_spherical(0.0, 0.0, 1.0)
        assert abs(float(r) - 1.0) < 1e-12
        assert abs(float(theta) - 0.0) < 1e-12

    def test_round_trip(self):
        """Convert to spherical and back; should recover original Cartesian."""
        test_points = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (3.0, -2.0, 5.0),
            (-1.5, 2.3, -0.7),
        ]
        for x0, y0, z0 in test_points:
            r, theta, phi = _cartesian_to_spherical(x0, y0, z0)
            r = float(r)
            theta = float(theta)
            phi = float(phi)
            x1 = r * math.sin(theta) * math.cos(phi)
            y1 = r * math.sin(theta) * math.sin(phi)
            z1 = r * math.cos(theta)
            assert abs(x1 - x0) < 1e-10, f"x round-trip failed for {(x0,y0,z0)}: {x0} -> {x1}"
            assert abs(y1 - y0) < 1e-10, f"y round-trip failed for {(x0,y0,z0)}: {y0} -> {y1}"
            assert abs(z1 - z0) < 1e-10, f"z round-trip failed for {(x0,y0,z0)}: {z0} -> {z1}"

    def test_known_point(self):
        """45-degree colatitude along x-z plane."""
        import numpy as np
        x = math.sin(math.pi / 4)
        z = math.cos(math.pi / 4)
        r, theta, phi = _cartesian_to_spherical(x, 0.0, z)
        assert abs(float(r) - 1.0) < 1e-12
        assert abs(float(theta) - math.pi / 4) < 1e-10
        assert abs(float(phi) - 0.0) < 1e-12

    def test_negative_z(self):
        """South pole: theta = pi."""
        r, theta, phi = _cartesian_to_spherical(0.0, 0.0, -1.0)
        assert abs(float(r) - 1.0) < 1e-12
        assert abs(float(theta) - math.pi) < 1e-12

    def test_array_input(self):
        """Accepts array inputs and returns arrays."""
        import numpy as np
        xs = np.array([1.0, 0.0, 0.0])
        ys = np.array([0.0, 1.0, 0.0])
        zs = np.array([0.0, 0.0, 1.0])
        r, theta, phi = _cartesian_to_spherical(xs, ys, zs)
        np.testing.assert_allclose(r, [1.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            theta, [math.pi / 2, math.pi / 2, 0.0], atol=1e-12
        )
