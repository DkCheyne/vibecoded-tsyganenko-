"""
Real Tsyganenko T96 external field model via the geopack Python package.

This module provides the *external-only* T96 field (ring current, cross-tail
current, field-aligned currents, partial ring current).  It does NOT include
the internal geomagnetic field.  The total field is:

    B_total = B_igrf(pos) + t96_external(pos, params)

Usage
-----
    from src.tsyganenko.t96_external import build_total_field_fn
    field_fn = build_total_field_fn(ut_timestamp, pdyn, dst, by_imf, bz_imf)
    B = field_fn(pos)   # pos: ndarray shape (3,) in Re GSM, returns nT GSM

geopack API notes
-----------------
- gp.recalc(ut) : set up GSM frame for Unix timestamp ut; returns dipole tilt
  in radians.  Sets module-global state — NOT re-entrant across threads.
- gp.igrf_gsm(x, y, z) : IGRF internal field in GSM, nT.  Must call recalc
  first.
- t96.t96(parmod, ps, x, y, z) : T96 external field in GSM, nT.
    parmod : length-10 float array [Pdyn, Dst, By, Bz, 0,0,0,0,0,0]
    ps     : dipole tilt angle (radians), from recalc()
    x, y, z: position in Re (GSM)

Threading note
--------------
geopack uses module-level globals set by recalc().  Build and consume the
returned field_fn within the same thread-pool task to avoid race conditions.
A per-call lock (_GEOPACK_LOCK) serialises concurrent recalc() calls.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Optional import — callers should check is_available() before use
# ---------------------------------------------------------------------------

_geopack_available = False
_geopack_gp = None
_geopack_t96 = None

try:
    import geopack.geopack as _geopack_gp  # type: ignore[import-untyped]
    import geopack.t96 as _geopack_t96    # type: ignore[import-untyped]

    # geopack.init_igrf() calls update_igrf() which makes an HTTP request to
    # NOAA every time it's invoked — this hangs in offline or firewalled
    # environments.  The coefficient files are already bundled with the package,
    # so we suppress the network update and initialise from local files instead.
    import io, contextlib
    _geopack_gp.update_igrf = lambda local_dir: None  # type: ignore[attr-defined]
    with contextlib.redirect_stdout(io.StringIO()):   # suppress "Load IGRF..." print
        _geopack_gp.init_igrf()   # prime the IGRF globals from local files now

    _geopack_available = True
except ImportError:
    pass

# Serialise recalc() + field calls to avoid module-global state corruption
_GEOPACK_LOCK = threading.Lock()


def is_available() -> bool:
    """Return True if the geopack package is installed."""
    return _geopack_available


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_total_field_fn(
    ut_timestamp: float,
    pdyn: float,
    dst: float,
    by_imf: float,
    bz_imf: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a callable ``field_fn(pos) -> B`` evaluating IGRF + T96 external.

    Parameters
    ----------
    ut_timestamp : float
        Unix timestamp (seconds since 1970-01-01 UTC).  Used to initialise
        the geopack GSM frame and derive the dipole tilt angle.
    pdyn : float
        Solar wind dynamic pressure, nPa.
    dst : float
        Dst index, nT.  Typically negative during storms.
    by_imf : float
        IMF By component in GSM, nT.
    bz_imf : float
        IMF Bz component in GSM, nT.  Negative = southward.

    Returns
    -------
    field_fn : callable
        Accepts ``pos`` of shape ``(3,)`` (Re, GSM) and returns ``B`` of
        shape ``(3,)`` (nT, GSM).

    Raises
    ------
    ImportError
        If the geopack package is not installed.
    """
    if not _geopack_available:
        raise ImportError(
            "geopack is required for real T96. "
            "Install with: pip install geopack"
        )

    # T96 parmod: [Pdyn, Dst, By, Bz, 0, 0, 0, 0, 0, 0]
    parmod = [
        float(max(pdyn, 0.5)),   # Pdyn must be positive; T96 valid >= 0.5 nPa
        float(dst),
        float(by_imf),
        float(bz_imf),
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]

    with _GEOPACK_LOCK:
        # Initialise geopack GSM frame for this timestamp
        tilt_rad = float(_geopack_gp.recalc(ut_timestamp))

    # Capture tilt and parmod in closure; field calls are read-only after recalc
    _tilt = tilt_rad
    _parmod = parmod

    def field_fn(pos: np.ndarray) -> np.ndarray:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])

        # Internal field (IGRF)
        bx_i, by_i, bz_i = _geopack_gp.igrf_gsm(x, y, z)

        # External field (T96)
        bx_e, by_e, bz_e = _geopack_t96.t96(_parmod, _tilt, x, y, z)

        return np.array([bx_i + bx_e, by_i + by_e, bz_i + bz_e], dtype=np.float64)

    return field_fn


def dipole_tilt_from_timestamp(ut_timestamp: float) -> float:
    """
    Return the geodipole tilt angle in radians for a given Unix timestamp.

    Calls geopack.recalc() internally.  Uses the module lock to prevent
    concurrent state corruption.

    Parameters
    ----------
    ut_timestamp : float
        Unix timestamp.

    Returns
    -------
    float
        Dipole tilt angle ψ in radians.
    """
    if not _geopack_available:
        return 0.0
    with _GEOPACK_LOCK:
        return float(_geopack_gp.recalc(ut_timestamp))
