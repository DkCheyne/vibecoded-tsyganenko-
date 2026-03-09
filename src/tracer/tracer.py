"""
CPU field line tracer using adaptive RK45 (Dormand-Prince) integration.

Traces magnetic field lines by integrating:

    dr/ds = B(r) / |B(r)|

where s is the arc-length parameter.

References
----------
Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge-Kutta
formulae. Journal of Computational and Applied Mathematics, 6(1), 19–26.

Hairer, E., Nørsett, S. P., & Wanner, G. (1993). Solving Ordinary
Differential Equations I: Nonstiff Problems (2nd ed.). Springer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

__all__ = [
    "TracerConfig",
    "TraceResult",
    "trace_field_line",
    "trace_field_lines",
    "make_dipole_seeds",
    "make_equatorial_seeds",
]

# ---------------------------------------------------------------------------
# Dormand-Prince RK45 coefficients
# Butcher tableau from Dormand & Prince (1980), Table 1.
# ---------------------------------------------------------------------------

# Stage weights (a_ij)
_A10 = 1.0 / 5.0

_A20 = 3.0 / 40.0
_A21 = 9.0 / 40.0

_A30 = 44.0 / 45.0
_A31 = -56.0 / 15.0
_A32 = 32.0 / 9.0

_A40 = 19372.0 / 6561.0
_A41 = -25360.0 / 2187.0
_A42 = 64448.0 / 6561.0
_A43 = -212.0 / 729.0

_A50 = 9017.0 / 3168.0
_A51 = -355.0 / 33.0
_A52 = 46732.0 / 5247.0
_A53 = 49.0 / 176.0
_A54 = -5103.0 / 18656.0

# 5th-order solution weights (b_i)
_B5_0 = 35.0 / 384.0
_B5_2 = 500.0 / 1113.0
_B5_3 = 125.0 / 192.0
_B5_4 = -2187.0 / 6784.0
_B5_5 = 11.0 / 84.0

# 4th-order solution weights (b*_i) — for error estimate
_B4_0 = 5179.0 / 57600.0
_B4_2 = 7571.0 / 16695.0
_B4_3 = 393.0 / 640.0
_B4_4 = -92097.0 / 339200.0
_B4_5 = 187.0 / 2100.0
_B4_6 = 1.0 / 40.0


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class TracerConfig:
    """Configuration for the adaptive RK45 field line tracer.

    Parameters
    ----------
    ds_init : float
        Initial arc-length step size (Re).
    ds_min : float
        Minimum allowed step size (Re). Tracing stops if ds falls below this.
    ds_max : float
        Maximum allowed step size (Re).
    r_inner : float
        Inner boundary radius (Re). Tracing stops when r <= r_inner.
    r_outer : float
        Outer boundary radius (Re). Tracing stops when r >= r_outer.
    rtol : float
        Relative tolerance for step-size control.
    atol : float
        Absolute tolerance for step-size control (Re).
    safety : float
        Safety factor for step-size scaling (< 1).
    max_factor : float
        Maximum step-size growth factor per step.
    min_factor : float
        Minimum step-size reduction factor per step.
    max_steps : int
        Maximum number of integration steps per direction.
    both_directions : bool
        If True, trace in both +B and -B directions from the seed and
        concatenate the trajectories (forward reversed ++ seed ++ backward).
    """

    ds_init: float = 0.1
    ds_min: float = 1e-5
    ds_max: float = 0.5
    r_inner: float = 1.0
    r_outer: float = 20.0
    rtol: float = 1e-7
    atol: float = 1e-7
    safety: float = 0.9
    max_factor: float = 10.0
    min_factor: float = 0.1
    max_steps: int = 50_000
    both_directions: bool = True


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class TraceResult:
    """Result of tracing a single field line.

    Attributes
    ----------
    trajectory : np.ndarray, shape (N, 3)
        Traced positions in Re.
    arc_lengths : np.ndarray, shape (N,)
        Cumulative arc-length at each point (Re).
    terminated_inner : bool
        True if the trace hit the inner boundary (r <= r_inner).
    terminated_outer : bool
        True if the trace hit the outer boundary (r >= r_outer).
    terminated_max_steps : bool
        True if the trace exhausted max_steps.
    terminated_ds_min : bool
        True if the step size fell below ds_min.
    n_steps : int
        Total number of integration steps taken.
    """

    trajectory: np.ndarray
    arc_lengths: np.ndarray
    terminated_inner: bool = False
    terminated_outer: bool = False
    terminated_max_steps: bool = False
    terminated_ds_min: bool = False
    n_steps: int = 0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _unit_field(
    r: np.ndarray,
    field_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Return the unit vector B/|B| at position *r*.

    Parameters
    ----------
    r : np.ndarray, shape (3,)
        Position vector (Re).
    field_fn : callable
        Accepts shape-(3,) position, returns shape-(3,) field vector.

    Returns
    -------
    np.ndarray, shape (3,)
        Unit field vector, or zero vector if |B| == 0.
    """
    B = field_fn(r)
    mag = float(np.linalg.norm(B))
    if mag == 0.0:
        return np.zeros(3, dtype=np.float64)
    return B / mag


def _dp_step(
    r: np.ndarray,
    ds: float,
    field_fn: Callable[[np.ndarray], np.ndarray],
    sign: float,
    atol: float,
    rtol: float,
) -> Tuple[np.ndarray, float]:
    """Perform one Dormand-Prince RK45 step.

    Evaluates 7 stages of the Dormand-Prince method, computes the 5th-order
    solution and the local truncation error estimate.

    Parameters
    ----------
    r : np.ndarray, shape (3,)
        Current position (Re).
    ds : float
        Proposed step size (Re).
    field_fn : callable
        Field evaluation callable.
    sign : float
        +1.0 or -1.0 to control tracing direction along B.
    atol, rtol : float
        Absolute and relative tolerances for error normalisation.

    Returns
    -------
    r_new : np.ndarray, shape (3,)
        5th-order position estimate after the step.
    err : float
        Scalar error estimate (dimensionless, normalised by tolerance).
        Values <= 1 indicate the step is within tolerance.
    """
    # Stage 0
    k0 = sign * _unit_field(r, field_fn)

    # Stage 1
    k1 = sign * _unit_field(r + ds * _A10 * k0, field_fn)

    # Stage 2
    k2 = sign * _unit_field(r + ds * (_A20 * k0 + _A21 * k1), field_fn)

    # Stage 3
    k3 = sign * _unit_field(
        r + ds * (_A30 * k0 + _A31 * k1 + _A32 * k2), field_fn
    )

    # Stage 4
    k4 = sign * _unit_field(
        r + ds * (_A40 * k0 + _A41 * k1 + _A42 * k2 + _A43 * k3), field_fn
    )

    # Stage 5
    k5 = sign * _unit_field(
        r + ds * (_A50 * k0 + _A51 * k1 + _A52 * k2 + _A53 * k3 + _A54 * k4),
        field_fn,
    )

    # 5th-order solution
    r5 = r + ds * (_B5_0 * k0 + _B5_2 * k2 + _B5_3 * k3 + _B5_4 * k4 + _B5_5 * k5)

    # Stage 6 (FSAL: this equals k0 of the next step)
    k6 = sign * _unit_field(r5, field_fn)

    # 4th-order solution (for error estimate only)
    r4 = r + ds * (
        _B4_0 * k0
        + _B4_2 * k2
        + _B4_3 * k3
        + _B4_4 * k4
        + _B4_5 * k5
        + _B4_6 * k6
    )

    # Local truncation error vector
    delta = r5 - r4  # shape (3,)

    # Mixed absolute/relative error norm (RMS over components)
    # sc_i = atol + rtol * max(|r_i|, |r5_i|)
    sc = atol + rtol * np.maximum(np.abs(r), np.abs(r5))
    err = float(np.sqrt(np.mean((delta / sc) ** 2)))

    return r5, err


def _next_ds(
    err: float,
    ds: float,
    safety: float,
    min_factor: float,
    max_factor: float,
) -> float:
    """Compute the next step size using the standard RK45 PI controller.

    Uses the formula:  ds_new = ds * safety * err^(-1/5)
    clamped to [min_factor * ds, max_factor * ds].

    Parameters
    ----------
    err : float
        Normalised error from the current step (dimensionless).
    ds : float
        Current step size (Re).
    safety, min_factor, max_factor : float
        Controller parameters from TracerConfig.

    Returns
    -------
    float
        Proposed next step size (Re).
    """
    if err == 0.0:
        factor = max_factor
    else:
        factor = safety * (err ** (-0.2))
    factor = max(min_factor, min(max_factor, factor))
    return ds * factor


# ---------------------------------------------------------------------------
# Single-direction tracer
# ---------------------------------------------------------------------------


def _trace_one_direction(
    seed: np.ndarray,
    field_fn: Callable[[np.ndarray], np.ndarray],
    cfg: TracerConfig,
    sign: float,
) -> Tuple[List[np.ndarray], List[float], bool, bool, bool, bool, int]:
    """Trace a field line in one direction from *seed*.

    Parameters
    ----------
    seed : np.ndarray, shape (3,)
        Starting position (Re).
    field_fn : callable
        Magnetic field callable: r (3,) -> B (3,).
    cfg : TracerConfig
        Tracer configuration.
    sign : float
        +1.0 to trace along +B, -1.0 to trace along -B.

    Returns
    -------
    points : list of np.ndarray
        Trajectory points (does NOT include the seed itself).
    arc_lens : list of float
        Cumulative arc-lengths corresponding to each point.
    hit_inner, hit_outer, hit_max_steps, hit_ds_min : bool
        Termination flags.
    n_steps : int
        Number of integration steps taken.
    """
    points: List[np.ndarray] = []
    arc_lens: List[float] = []

    r = seed.copy()
    ds = cfg.ds_init
    s = 0.0  # cumulative arc-length

    hit_inner = False
    hit_outer = False
    hit_max_steps = False
    hit_ds_min = False
    n_steps = 0

    for _ in range(cfg.max_steps):
        # Attempt a step
        r_new, err = _dp_step(r, ds, field_fn, sign, cfg.atol, cfg.rtol)

        if err <= 1.0 or ds <= cfg.ds_min:
            # Accept the step
            step_len = float(np.linalg.norm(r_new - r))
            s += step_len
            r = r_new
            n_steps += 1
            points.append(r.copy())
            arc_lens.append(s)

            # Check termination conditions AFTER accepting the step
            r_mag = float(np.linalg.norm(r))
            if r_mag <= cfg.r_inner:
                hit_inner = True
                break
            if r_mag >= cfg.r_outer:
                hit_outer = True
                break

            # Compute next step size
            ds = _next_ds(err, ds, cfg.safety, cfg.min_factor, cfg.max_factor)
            ds = max(cfg.ds_min, min(cfg.ds_max, ds))
        else:
            # Reject the step — reduce ds and retry
            ds = _next_ds(err, ds, cfg.safety, cfg.min_factor, cfg.max_factor)
            ds = max(cfg.ds_min, min(cfg.ds_max, ds))
            if ds <= cfg.ds_min:
                hit_ds_min = True
                break
    else:
        hit_max_steps = True

    return points, arc_lens, hit_inner, hit_outer, hit_max_steps, hit_ds_min, n_steps


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def trace_field_line(
    seed: np.ndarray,
    field_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Optional[TracerConfig] = None,
) -> TraceResult:
    """Trace a single magnetic field line from *seed*.

    Parameters
    ----------
    seed : np.ndarray, shape (3,)
        Starting position in Re (GSM or any consistent frame).
    field_fn : callable
        Magnetic field function: accepts shape-(3,) position array,
        returns shape-(3,) field vector in any consistent units.
        The tracer only uses the direction (B/|B|), so units cancel.
    cfg : TracerConfig, optional
        Tracer configuration. Uses defaults if not provided.

    Returns
    -------
    TraceResult
        Traced trajectory and termination metadata.

    Notes
    -----
    When ``cfg.both_directions`` is True the tracer integrates in both
    the +B and -B directions from the seed.  The returned trajectory is
    ordered as::

        [forward_reversed ... seed ... backward]

    so that the array runs continuously from one footpoint to the other.
    """
    if cfg is None:
        cfg = TracerConfig()

    seed = np.asarray(seed, dtype=np.float64)

    if cfg.both_directions:
        # Forward direction (+B)
        fwd_pts, fwd_arcs, fwd_inner, fwd_outer, fwd_max, fwd_dsmin, fwd_n = (
            _trace_one_direction(seed, field_fn, cfg, sign=+1.0)
        )

        # Backward direction (-B)
        bwd_pts, bwd_arcs, bwd_inner, bwd_outer, bwd_max, bwd_dsmin, bwd_n = (
            _trace_one_direction(seed, field_fn, cfg, sign=-1.0)
        )

        # Build combined trajectory: backward (reversed) + seed + forward
        # Arc-lengths: backward arcs are negated and reversed
        all_pts: List[np.ndarray] = []
        all_arcs: List[float] = []

        if bwd_pts:
            bwd_pts_rev = list(reversed(bwd_pts))
            bwd_arcs_rev = [-a for a in reversed(bwd_arcs)]
            all_pts.extend(bwd_pts_rev)
            all_arcs.extend(bwd_arcs_rev)

        # Seed point
        all_pts.append(seed.copy())
        all_arcs.append(0.0)

        if fwd_pts:
            all_pts.extend(fwd_pts)
            all_arcs.extend(fwd_arcs)

        trajectory = np.array(all_pts, dtype=np.float64)
        arc_lengths = np.array(all_arcs, dtype=np.float64)

        terminated_inner = fwd_inner or bwd_inner
        terminated_outer = fwd_outer or bwd_outer
        terminated_max_steps = fwd_max or bwd_max
        terminated_ds_min = fwd_dsmin or bwd_dsmin
        n_steps = fwd_n + bwd_n

    else:
        pts, arcs, hit_inner, hit_outer, hit_max, hit_dsmin, n_steps = (
            _trace_one_direction(seed, field_fn, cfg, sign=+1.0)
        )

        # Prepend the seed point
        all_pts = [seed.copy()] + pts
        all_arcs = [0.0] + arcs

        trajectory = np.array(all_pts, dtype=np.float64)
        arc_lengths = np.array(all_arcs, dtype=np.float64)

        terminated_inner = hit_inner
        terminated_outer = hit_outer
        terminated_max_steps = hit_max
        terminated_ds_min = hit_dsmin

    return TraceResult(
        trajectory=trajectory,
        arc_lengths=arc_lengths,
        terminated_inner=terminated_inner,
        terminated_outer=terminated_outer,
        terminated_max_steps=terminated_max_steps,
        terminated_ds_min=terminated_ds_min,
        n_steps=n_steps,
    )


def trace_field_lines(
    seeds: np.ndarray,
    field_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Optional[TracerConfig] = None,
) -> List[TraceResult]:
    """Trace multiple field lines from an array of seed points.

    Parameters
    ----------
    seeds : np.ndarray, shape (N, 3)
        Array of seed positions (Re).
    field_fn : callable
        Magnetic field callable (same signature as for :func:`trace_field_line`).
    cfg : TracerConfig, optional
        Shared tracer configuration.

    Returns
    -------
    list of TraceResult
        One result per seed point, in the same order as *seeds*.

    Notes
    -----
    This is a pure-Python loop over seeds (CPU fallback).  A GPU-accelerated
    version is provided in ``src/tracer/tracer_kernel.cu``.
    """
    if cfg is None:
        cfg = TracerConfig()
    seeds = np.asarray(seeds, dtype=np.float64)
    if seeds.ndim == 1:
        seeds = seeds[np.newaxis, :]
    return [trace_field_line(seeds[i], field_fn, cfg) for i in range(len(seeds))]


# ---------------------------------------------------------------------------
# Seed point generators
# ---------------------------------------------------------------------------


def make_dipole_seeds(
    latitudes_deg: np.ndarray,
    longitudes_deg: Optional[np.ndarray] = None,
    r: float = 1.01,
) -> np.ndarray:
    """Generate seed points on a sphere at radius *r* Re.

    Seeds are placed just above the inner boundary (default r=1.01 Re)
    so that the tracer can integrate outward without immediately
    triggering the inner-boundary termination condition.

    Parameters
    ----------
    latitudes_deg : np.ndarray, shape (N,)
        Magnetic latitudes in degrees (positive = northern hemisphere).
    longitudes_deg : np.ndarray, shape (M,) or None
        Longitudes in degrees.  If None, defaults to [0.0] (noon meridian).
    r : float
        Radial distance of seed points (Re).  Default 1.01 Re (just above
        Earth's surface at r_inner = 1.0 Re).

    Returns
    -------
    np.ndarray, shape (N*M, 3)
        Cartesian seed positions (Re).
    """
    latitudes_deg = np.asarray(latitudes_deg, dtype=np.float64)
    if longitudes_deg is None:
        longitudes_deg = np.array([0.0])
    longitudes_deg = np.asarray(longitudes_deg, dtype=np.float64)

    seeds = []
    for lat in latitudes_deg:
        for lon in longitudes_deg:
            lat_r = math.radians(lat)
            lon_r = math.radians(lon)
            x = r * math.cos(lat_r) * math.cos(lon_r)
            y = r * math.cos(lat_r) * math.sin(lon_r)
            z = r * math.sin(lat_r)
            seeds.append([x, y, z])

    return np.array(seeds, dtype=np.float64)


def make_equatorial_seeds(
    r_min: float = 3.0,
    r_max: float = 15.0,
    n_radial: int = 20,
    longitudes_deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate seed points in the equatorial plane (z=0).

    Parameters
    ----------
    r_min, r_max : float
        Radial range (Re).
    n_radial : int
        Number of radial points.
    longitudes_deg : np.ndarray or None
        Azimuthal angles (degrees from +x axis).  Defaults to [0, 90, 180, 270].

    Returns
    -------
    np.ndarray, shape (n_radial * n_lon, 3)
        Cartesian seed positions in the equatorial plane (Re).
    """
    if longitudes_deg is None:
        longitudes_deg = np.array([0.0, 90.0, 180.0, 270.0])
    longitudes_deg = np.asarray(longitudes_deg, dtype=np.float64)

    radii = np.linspace(r_min, r_max, n_radial)
    seeds = []
    for r_val in radii:
        for lon in longitudes_deg:
            lon_r = math.radians(lon)
            x = r_val * math.cos(lon_r)
            y = r_val * math.sin(lon_r)
            z = 0.0
            seeds.append([x, y, z])

    return np.array(seeds, dtype=np.float64)
