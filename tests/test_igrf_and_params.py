"""
tests/test_igrf_and_params.py
==============================
Integration tests verifying:
  1. Shim modules (core, model, parser, loader) are importable.
  2. legendre.py exports both schmidt_legendre and compute_legendre.
  3. compute_legendre is the same function as schmidt_legendre.
  4. _cartesian_to_spherical round-trip (via core shim).
  5. __init__.py package-level imports work.
"""

import math
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Shim importability
# ---------------------------------------------------------------------------

class TestShimImports:
    def test_core_importable(self):
        import src.igrf.core  # noqa: F401

    def test_model_importable(self):
        import src.igrf.model  # noqa: F401

    def test_parser_importable(self):
        import src.igrf.parser  # noqa: F401

    def test_loader_importable(self):
        import src.igrf.loader  # noqa: F401

    def test_package_importable(self):
        import src.igrf  # noqa: F401


# ---------------------------------------------------------------------------
# 2 & 3. Legendre alias
# ---------------------------------------------------------------------------

class TestLegendreAlias:
    def test_schmidt_legendre_exported(self):
        from src.igrf.legendre import schmidt_legendre
        assert callable(schmidt_legendre)

    def test_compute_legendre_exported(self):
        from src.igrf.legendre import compute_legendre
        assert callable(compute_legendre)

    def test_alias_is_same_object(self):
        from src.igrf.legendre import schmidt_legendre, compute_legendre
        assert compute_legendre is schmidt_legendre

    def test_alias_produces_same_result(self):
        from src.igrf.legendre import schmidt_legendre, compute_legendre
        theta = math.radians(45.0)
        P1, dP1 = schmidt_legendre(5, theta)
        P2, dP2 = compute_legendre(5, theta)
        np.testing.assert_array_equal(P1, P2)
        np.testing.assert_array_equal(dP1, dP2)

    def test_core_exports_compute_legendre(self):
        from src.igrf.core import compute_legendre
        assert callable(compute_legendre)

    def test_legendre_p00_is_one(self):
        from src.igrf.legendre import schmidt_legendre
        P, _ = schmidt_legendre(3, 0.5)
        assert abs(P[0, 0] - 1.0) < 1e-14

    def test_legendre_shape(self):
        from src.igrf.legendre import schmidt_legendre
        n_max = 4
        P, dP = schmidt_legendre(n_max, 1.0)
        assert P.shape == (n_max + 1, n_max + 1)
        assert dP.shape == (n_max + 1, n_max + 1)


# ---------------------------------------------------------------------------
# 4. _cartesian_to_spherical round-trip (via core shim)
# ---------------------------------------------------------------------------

class TestCartesianToSpherical:
    @pytest.fixture(autouse=True)
    def _import(self):
        try:
            from src.igrf.core import _cartesian_to_spherical
            self.fn = _cartesian_to_spherical
        except (ImportError, AttributeError):
            pytest.skip("_cartesian_to_spherical not available")

    def test_round_trip(self):
        test_points = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (3.0, -2.0, 5.0),
        ]
        for x0, y0, z0 in test_points:
            r, theta, phi = self.fn(x0, y0, z0)
            r, theta, phi = float(r), float(theta), float(phi)
            x1 = r * math.sin(theta) * math.cos(phi)
            y1 = r * math.sin(theta) * math.sin(phi)
            z1 = r * math.cos(theta)
            assert abs(x1 - x0) < 1e-10, f"x round-trip failed: {x0} -> {x1}"
            assert abs(y1 - y0) < 1e-10, f"y round-trip failed: {y0} -> {y1}"
            assert abs(z1 - z0) < 1e-10, f"z round-trip failed: {z0} -> {z1}"

    def test_north_pole(self):
        r, theta, phi = self.fn(0.0, 0.0, 2.0)
        assert abs(float(r) - 2.0) < 1e-12
        assert abs(float(theta) - 0.0) < 1e-12

    def test_equator_x(self):
        r, theta, phi = self.fn(3.0, 0.0, 0.0)
        assert abs(float(r) - 3.0) < 1e-12
        assert abs(float(theta) - math.pi / 2) < 1e-12
        assert abs(float(phi) - 0.0) < 1e-12
