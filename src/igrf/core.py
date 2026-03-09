"""
src/igrf/core.py
================
Compatibility shim — re-exports from canonical modules.

The CANONICAL implementations live in:
  - igrf.py        (field evaluation)
  - coefficients.py (parser)
  - legendre.py    (Legendre functions)

This file exists only for backward compatibility with code that imports
from src.igrf.core.
"""

# Re-export everything from canonical modules
from .igrf import *  # noqa: F401, F403
from .coefficients import *  # noqa: F401, F403
from .legendre import schmidt_legendre, compute_legendre  # noqa: F401

# ---------------------------------------------------------------------------
# _cartesian_to_spherical — utility used by test_igrf_coords.py
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402


def _cartesian_to_spherical(x, y, z):
    """
    Convert Cartesian (x, y, z) to spherical (r, theta, phi).

    Parameters
    ----------
    x, y, z : float or array-like
        Cartesian coordinates (any consistent units).

    Returns
    -------
    r     : radial distance, sqrt(x^2 + y^2 + z^2)
    theta : colatitude in radians, arccos(z / r),  0 at +z pole
    phi   : azimuth in radians, atan2(y, x),  range (-pi, pi]
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r, -1.0, 1.0))
    phi = np.arctan2(y, x)
    return r, theta, phi
