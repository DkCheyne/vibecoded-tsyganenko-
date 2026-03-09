"""
Tests for the IGRF-13 coefficient loader and core field evaluation.

These tests require the IGRF-13 coefficient file to be present.
If it is not present, the loader will attempt to download it automatically.

To pre-download:
    python tools/download_igrf13.py

Reference spot-check values
---------------------------
From the IGRF-13 coefficient file (igrf13coeffs.txt), epoch 2020.0:
  g(1,0) = -29404.5 nT   (main dipole term)
  g(1,1) = -1450.7  nT
  h(1,1) =  4652.9  nT

Source: https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt
        Alken et al. (2021), Earth Planets Space, 73, 49.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _coeff_file_available() -> bool:
    """Return True if the IGRF-13 coefficient file can be found or downloaded."""
    from igrf.coefficients import _DEFAULT_COEFF_FILE, _ENV_COEFF_PATH
    env_path = os.environ.get(_ENV_COEFF_PATH)
    if env_path and Path(env_path).exists():
        return True
    return _DEFAULT_COEFF_FILE.exists()


# ---------------------------------------------------------------------------
# TestCoefficientsLoader
# ---------------------------------------------------------------------------


class TestCoefficientsLoader:
    """Tests for IGRFCoefficients and load_igrf13."""

    def test_imports(self):
        """IGRFCoefficients and load_igrf13 must be importable from coefficients."""
        from igrf.coefficients import IGRFCoefficients, load_igrf13  # noqa: F401

    def test_igrf_coefficients_is_dataclass(self):
        """IGRFCoefficients must be a dataclass with required fields."""
        from igrf.coefficients import IGRFCoefficients
        import dataclasses

        assert dataclasses.is_dataclass(IGRFCoefficients)
        field_names = {f.name for f in dataclasses.fields(IGRFCoefficients)}
        required = {"n_max", "epochs", "g", "h", "g_sv", "h_sv"}
        assert required.issubset(field_names), (
            f"Missing fields: {required - field_names}"
        )

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_load_igrf13_returns_igrf_coefficients(self):
        """load_igrf13() must return an IGRFCoefficients instance."""
        from igrf.coefficients import IGRFCoefficients, load_igrf13

        coeffs = load_igrf13()
        assert isinstance(coeffs, IGRFCoefficients)

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_n_max(self):
        """n_max must be 13 for IGRF-13."""
        from igrf.coefficients import load_igrf13

        coeffs = load_igrf13()
        assert coeffs.n_max == 13, f"Expected n_max=13, got {coeffs.n_max}"

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_epochs_shape_and_values(self):
        """epochs must be a 1-D array starting at 1900.0."""
        from igrf.coefficients import load_igrf13

        coeffs = load_igrf13()
        assert coeffs.epochs.ndim == 1
        assert len(coeffs.epochs) > 0
        assert coeffs.epochs[0] == pytest.approx(1900.0)
        # IGRF-13 has epochs 1900, 1905, ..., 2020 → 25 definitive epochs
        # plus the 2020.0 epoch itself; total 25 epochs
        assert len(coeffs.epochs) >= 25

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_g_h_shapes(self):
        """g and h must have shape (n_max+1, n_max+1, n_epochs)."""
        from igrf.coefficients import load_igrf13

        coeffs = load_igrf13()
        n = coeffs.n_max
        ne = len(coeffs.epochs)
        assert coeffs.g.shape == (n + 1, n + 1, ne), (
            f"g.shape={coeffs.g.shape}, expected ({n+1},{n+1},{ne})"
        )
        assert coeffs.h.shape == (n + 1, n + 1, ne), (
            f"h.shape={coeffs.h.shape}, expected ({n+1},{n+1},{ne})"
        )

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_g_sv_h_sv_shapes(self):
        """g_sv and h_sv must have shape (n_max+1, n_max+1)."""
        from igrf.coefficients import load_igrf13

        coeffs = load_igrf13()
        n = coeffs.n_max
        assert coeffs.g_sv.shape == (n + 1, n + 1)
        assert coeffs.h_sv.shape == (n + 1, n + 1)

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_spot_check_2020_epoch(self):
        """
        Spot-check g(1,0), g(1,1), h(1,1) at epoch 2020.0.

        Reference values from igrf13coeffs.txt (NOAA/IAGA):
          g(1,0,2020.0) = -29404.5 nT
          g(1,1,2020.0) =  -1450.7 nT
          h(1,1,2020.0) =   4652.9 nT

        Source: https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt
        """
        from igrf.coefficients import load_igrf13

        coeffs = load_igrf13()

        # Find index of epoch 2020.0
        epoch_idx = np.where(np.isclose(coeffs.epochs, 2020.0))[0]
        assert len(epoch_idx) > 0, "Epoch 2020.0 not found in coefficients"
        idx = epoch_idx[0]

        assert coeffs.g[1, 0, idx] == pytest.approx(-29404.5, abs=1.0), (
            f"g(1,0,2020.0) = {coeffs.g[1,0,idx]:.1f}, expected -29404.5"
        )
        assert coeffs.g[1, 1, idx] == pytest.approx(-1450.7, abs=1.0), (
            f"g(1,1,2020.0) = {coeffs.g[1,1,idx]:.1f}, expected -1450.7"
        )
        assert coeffs.h[1, 1, idx] == pytest.approx(4652.9, abs=1.0), (
            f"h(1,1,2020.0) = {coeffs.h[1,1,idx]:.1f}, expected 4652.9"
        )

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_interpolate_coefficients(self):
        """interpolate_coefficients must return arrays of correct shape."""
        from igrf.coefficients import interpolate_coefficients, load_igrf13

        coeffs = load_igrf13()
        g_interp, h_interp = interpolate_coefficients(coeffs, 2021.5)
        n = coeffs.n_max
        assert g_interp.shape == (n + 1, n + 1)
        assert h_interp.shape == (n + 1, n + 1)
        # Extrapolated values should be finite
        assert np.all(np.isfinite(g_interp))
        assert np.all(np.isfinite(h_interp))

    @pytest.mark.skipif(
        not _coeff_file_available(),
        reason="IGRF-13 coefficient file not available (run tools/download_igrf13.py)",
    )
    def test_load_igrf13_explicit_path(self, tmp_path):
        """load_igrf13 must accept an explicit path argument."""
        from igrf.coefficients import _DEFAULT_COEFF_FILE, load_igrf13
        import shutil

        if not _DEFAULT_COEFF_FILE.exists():
            pytest.skip("Default coefficient file not present")

        # Copy to tmp_path
        dest = tmp_path / "igrf13coeffs.txt"
        shutil.copy(_DEFAULT_COEFF_FILE, dest)

        coeffs = load_igrf13(path=dest)
        assert coeffs.n_max == 13


# ---------------------------------------------------------------------------
# TestIGRFImports  (igrf.py imports)
# ---------------------------------------------------------------------------


class TestIGRFImports:
    """Verify that igrf.py can import from coefficients.py without error."""

    def test_igrf_module_imports(self):
        """src/igrf/igrf.py must import without ImportError."""
        try:
            import igrf.igrf  # noqa: F401
        except ImportError as exc:
            pytest.fail(f"igrf.igrf import failed: {exc}")

    def test_igrf_module_has_expected_names(self):
        """igrf.igrf must expose IGRFModel or compute_igrf."""
        import igrf.igrf as igrf_mod

        # At least one of these should exist
        has_model = hasattr(igrf_mod, "IGRFModel")
        has_compute = hasattr(igrf_mod, "compute_igrf")
        assert has_model or has_compute, (
            "igrf.igrf must define IGRFModel or compute_igrf"
        )


# ---------------------------------------------------------------------------
# TestSolarWindParams (params.py)
# ---------------------------------------------------------------------------


class TestSolarWindParams:
    """Tests for SolarWindParams.derive_pdyn."""

    def test_derive_pdyn_keyword_args(self):
        """derive_pdyn must accept density and speed as keyword arguments."""
        from src.ingest.params import SolarWindParams

        result = SolarWindParams.derive_pdyn(density=5.0, speed=400.0)
        expected = 1.6726e-6 * 5.0 * 400.0 ** 2
        assert result == pytest.approx(expected, rel=1e-6)

    def test_derive_pdyn_positional_args(self):
        """derive_pdyn must also work with positional arguments."""
        from src.ingest.params import SolarWindParams

        result = SolarWindParams.derive_pdyn(5.0, 400.0)
        expected = 1.6726e-6 * 5.0 * 400.0 ** 2
        assert result == pytest.approx(expected, rel=1e-6)

    def test_derive_pdyn_formula(self):
        """
        Verify the dynamic pressure formula.

        P_dyn = 1.6726e-6 * n * v^2  [nPa]
        For n=1 cm^-3, v=1 km/s: P_dyn = 1.6726e-6 nPa.
        """
        from src.ingest.params import SolarWindParams

        p = SolarWindParams.derive_pdyn(density=1.0, speed=1.0)
        assert p == pytest.approx(1.6726e-6, rel=1e-6)

    def test_derive_pdyn_typical_values(self):
        """
        Typical solar wind: n=5 cm^-3, v=400 km/s → ~1.346 nPa.

        Reference: Baumjohann & Treumann (1996), Basic Space Plasma Physics,
        Imperial College Press, p. 12.
        """
        from src.ingest.params import SolarWindParams

        p = SolarWindParams.derive_pdyn(density=5.0, speed=400.0)
        # 1.6726e-6 * 5 * 160000 = 1.33808 nPa
        assert p == pytest.approx(1.6726e-6 * 5.0 * 400.0 ** 2, rel=1e-6)
        assert 1.0 < p < 2.0, f"Typical pdyn should be ~1.3 nPa, got {p}"
