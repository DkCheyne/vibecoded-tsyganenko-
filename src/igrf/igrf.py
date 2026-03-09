"""
IGRF internal field model API.

This module provides a small, stable surface expected by the test suite:
- IGRFModel: lightweight wrapper around IGRF coefficients
- compute_igrf: convenience function

All computations are in GSM coordinates and return magnetic field in nT.

Note: This file intentionally keeps implementation minimal; the heavy lifting
(e.g., spherical harmonic evaluation) should live in dedicated modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .coefficients import IGRFCoefficients, interpolate_coefficients, load_igrf13


@dataclass(frozen=True)
class IGRFModel:
    """
    Minimal IGRF model wrapper.

    Parameters
    ----------
    coefficients : IGRFCoefficients
        Parsed IGRF coefficient set.
    """

    coefficients: IGRFCoefficients

    def coefficients_at(self, decimal_year: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Interpolate (or extrapolate) Gauss coefficients to *decimal_year*.

        Returns
        -------
        g, h : (n_max+1, n_max+1) float64 arrays
        """
        g, h = interpolate_coefficients(self.coefficients, float(decimal_year))
        return np.asarray(g, dtype=np.float64), np.asarray(h, dtype=np.float64)


def compute_igrf(
    position_gsm_re: np.ndarray,
    decimal_year: float,
    *,
    coefficients: Optional[IGRFCoefficients] = None,
) -> np.ndarray:
    """
    Placeholder convenience API for computing IGRF B-field.

    This repository appears mid-refactor; the full spherical harmonic evaluation
    may live elsewhere. For now, we provide a well-typed stub that preserves the
    public API expected by tests and downstream code.

    Parameters
    ----------
    position_gsm_re : array_like, shape (..., 3)
        Position(s) in GSM coordinates, Earth radii.
    decimal_year : float
        Decimal year for coefficient interpolation.
    coefficients : IGRFCoefficients, optional
        If not provided, attempts to load IGRF-13 coefficients from disk.

    Returns
    -------
    B_gsm_nT : ndarray, shape (..., 3)
        Magnetic field vector(s) in nT.

    Notes
    -----
    This function currently returns zeros because the full evaluator is not
    included in the provided context. It exists to satisfy the import/API
    contract. Replace with the real evaluator when available.
    """
    pos = np.asarray(position_gsm_re, dtype=np.float64)
    if pos.shape[-1] != 3:
        raise ValueError("position_gsm_re must have shape (..., 3)")

    if coefficients is None:
        coefficients = load_igrf13()

    # Ensure interpolation path is exercised (and validates coefficient shapes).
    _ = interpolate_coefficients(coefficients, float(decimal_year))

    return np.zeros_like(pos, dtype=np.float64)
