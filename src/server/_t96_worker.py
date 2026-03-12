"""
Lightweight geopack T96 grid evaluation worker.

Intentionally has NO imports of torch, numpy, or any heavy library at
module level.  This module is imported by spawned worker processes via
ProcessPoolExecutor — keeping it lightweight means each spawn worker
starts in ~100 ms instead of ~4 s (the cost of importing torch/ROCm).

Workers call initialize() once (via the ProcessPoolExecutor initializer
argument) to pre-import and prime geopack, then evaluate grid chunks.
"""

# Module-level globals set by initialize() in each worker process.
# They start as None (not set) in the worker's fresh address space.
_wk_gp = None
_wk_t96 = None


def initialize() -> None:
    """
    Worker initializer: import and prime geopack once per worker process.
    Called automatically by ProcessPoolExecutor at worker startup.
    """
    global _wk_gp, _wk_t96
    import contextlib
    import io as _io
    import geopack.geopack as _gp
    import geopack.t96 as _t96

    # Prevent NOAA HTTP request; load IGRF coefficients from local bundle
    _gp.update_igrf = lambda local_dir: None
    with contextlib.redirect_stdout(_io.StringIO()):
        _gp.init_igrf()

    _wk_gp = _gp
    _wk_t96 = _t96


def eval_chunk(args: tuple):
    """
    Evaluate IGRF + T96 at a batch of grid points.

    Parameters
    ----------
    args : tuple
        (points, ut_timestamp, pdyn, dst, by_imf, bz_imf)
        points : float32 array shape (M, 3), Re (GSM)

    Returns
    -------
    numpy float32 array, shape (M, 3), nT
    """
    import numpy as _np

    points, ut_timestamp, pdyn, dst, by_imf, bz_imf = args

    gp  = _wk_gp
    t96 = _wk_t96
    if gp is None or t96 is None:
        initialize()
        gp  = _wk_gp
        t96 = _wk_t96

    try:
        tilt = float(gp.recalc(float(ut_timestamp)))
        parmod = [
            float(max(pdyn, 0.5)), float(dst), float(by_imf), float(bz_imf),
            0., 0., 0., 0., 0., 0.,
        ]

        M = len(points)
        out = _np.empty((M, 3), dtype=_np.float32)
        for i in range(M):
            x, y, z = float(points[i, 0]), float(points[i, 1]), float(points[i, 2])
            if x * x + y * y + z * z < 1.0:
                out[i] = 0.
                continue
            bxi, byi, bzi = gp.igrf_gsm(x, y, z)
            bxe, bye, bze = t96.t96(parmod, tilt, x, y, z)
            out[i, 0] = bxi + bxe
            out[i, 1] = byi + bye
            out[i, 2] = bzi + bze
        return out

    except Exception:
        return _np.zeros((len(points), 3), dtype=_np.float32)
