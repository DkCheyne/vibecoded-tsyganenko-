import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import pytest


# --- Assumptions about tracer API (explicit) ---
#
# We do NOT invent repository APIs. Instead, we attempt to import the tracer
# module and discover a usable trace function from a small set of likely names.
#
# If none are found, tests fail with a clear message so the implementation can
# be wired up to a stable public API.
#
# Expected behavior of the trace function (minimum contract for these tests):
# - Inputs: seed position (3,), field function B(r)->(3,), direction (+1/-1),
#           r_min, r_max, max_steps, and tolerances/step controls.
# - Output: a polyline of points with shape (N,3) in GSM Re.
# - Optional: step sizes per accepted step and/or termination status.
#
# If the tracer returns a richer object, we adapt via accessors below.


def _import_tracer_module():
    try:
        import src.tracer as tracer  # type: ignore
        return tracer
    except Exception as e:
        pytest.fail(f"Failed to import src.tracer: {e}")


def _find_trace_callable(tracer_mod):
    # Try common names without guessing new APIs beyond name discovery.
    candidates = [
        "trace",
        "trace_field_line",
        "trace_fieldline",
        "trace_fieldline_cpu",
        "trace_field_line_cpu",
        "trace_fieldlines",
        "trace_fieldlines_cpu",
    ]
    for name in candidates:
        fn = getattr(tracer_mod, name, None)
        if callable(fn):
            return fn, name
    pytest.fail(
        "Could not find a trace function in src.tracer. "
        "Expected one of: " + ", ".join(candidates)
    )


@dataclass
class TraceResult:
    points: np.ndarray  # (N,3)
    hs: Optional[np.ndarray] = None  # (N-1,) step sizes in Re (if available)
    status: Optional[str] = None


def _as_trace_result(obj) -> TraceResult:
    """
    Adapt common return shapes to TraceResult without inventing new APIs.
    Supported:
      - ndarray points
      - (points,)
      - (points, hs)
      - (points, hs, status)
      - dict with keys: points, hs, status (any subset)
      - object with attributes: points, hs, status (any subset)
    """
    if isinstance(obj, np.ndarray):
        return TraceResult(points=obj)

    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            pytest.fail("Tracer returned an empty tuple/list.")
        points = np.asarray(obj[0], dtype=float)
        hs = None
        status = None
        if len(obj) >= 2 and obj[1] is not None:
            hs = np.asarray(obj[1], dtype=float)
        if len(obj) >= 3 and obj[2] is not None:
            status = str(obj[2])
        return TraceResult(points=points, hs=hs, status=status)

    if isinstance(obj, dict):
        points = np.asarray(obj.get("points"), dtype=float)
        hs = obj.get("hs", None)
        status = obj.get("status", None)
        return TraceResult(
            points=points,
            hs=None if hs is None else np.asarray(hs, dtype=float),
            status=None if status is None else str(status),
        )

    # Generic object with attributes — try both 'points' and 'trajectory'
    points = getattr(obj, "points", None) or getattr(obj, "trajectory", None)
    if points is None:
        pytest.fail(
            "Tracer returned an unsupported object type without a 'points'/'trajectory' attribute."
        )
    hs = getattr(obj, "hs", None) or getattr(obj, "arc_lengths", None)
    status = getattr(obj, "status", None)
    return TraceResult(
        points=np.asarray(points, dtype=float),
        hs=None if hs is None else np.asarray(hs, dtype=float),
        status=None if status is None else str(status),
    )


# --- Reference fields (analytical / synthetic) ---


def dipole_field_nT(r: np.ndarray, m: float = 1.0) -> np.ndarray:
    """
    Centered dipole aligned with +z axis.
    Returns a vector proportional to the physical dipole field; scale is irrelevant
    because the tracer should normalize B to Bhat.
    """
    x, y, z = r
    rr = float(np.linalg.norm(r))
    if rr == 0.0:
        return np.array([0.0, 0.0, 0.0])
    rhat = r / rr
    mvec = np.array([0.0, 0.0, m], dtype=float)
    mdotr = float(np.dot(mvec, rhat))
    # B ∝ (3 rhat (m·rhat) - m) / r^3
    return (3.0 * rhat * mdotr - mvec) / (rr**3)


def constant_field_nT(_: np.ndarray) -> np.ndarray:
    return np.array([1.0, 0.0, 0.0], dtype=float)


# --- Helpers ---


def lat_rad(r: np.ndarray) -> float:
    x, y, z = r
    return float(math.atan2(z, math.hypot(x, y)))


def radius_re(r: np.ndarray) -> float:
    return float(np.linalg.norm(r))


def expected_dipole_footpoint_lat(L: float, r_min: float) -> float:
    # r = L cos^2(lambda) => cos^2(lambda) = r/L
    if not (0.0 < r_min <= L):
        raise ValueError("Require 0 < r_min <= L for closed dipole line.")
    return float(math.acos(math.sqrt(r_min / L)))


def _call_trace(
    trace_fn: Callable,
    seed: np.ndarray,
    field_fn: Callable[[np.ndarray], np.ndarray],
    direction: int,
    r_min: float,
    r_max: float,
    max_steps: int,
):
    """
    Call the tracer adapting to TracerConfig-based or legacy signatures.
    """
    # Try TracerConfig-based API first (our actual implementation)
    try:
        from src.tracer.tracer import TracerConfig
        cfg = TracerConfig(
            r_inner=r_min,
            r_outer=r_max,
            max_steps=max_steps,
            both_directions=(direction == 0),
        )
        return trace_fn(seed, field_fn, cfg)
    except (ImportError, TypeError):
        pass

    # Fall back to keyword-rich calls for other APIs
    for kwargs in (
        dict(seed=seed, field_fn=field_fn, direction=direction,
             r_min=r_min, r_max=r_max, max_steps=max_steps),
        dict(r0=seed, field_fn=field_fn, direction=direction,
             r_min=r_min, r_max=r_max, max_steps=max_steps),
        dict(seed=seed, field=field_fn, direction=direction,
             r_min=r_min, r_max=r_max, max_steps=max_steps),
    ):
        try:
            return trace_fn(**kwargs)
        except TypeError:
            pass

    # Positional fallbacks
    positional_patterns: List[Tuple] = [
        (seed, field_fn, direction, r_min, r_max, max_steps),
        (seed, field_fn, direction),
        (seed, field_fn),
    ]
    last_err = None
    for args in positional_patterns:
        try:
            return trace_fn(*args)
        except TypeError as e:
            last_err = e
    pytest.fail(f"Could not call tracer function with supported signatures: {last_err}")


# --- Tests ---


def test_import_tracer_module():
    tracer = _import_tracer_module()
    assert tracer is not None


def test_dipole_conjugate_footpoints_latitude_roundtrip():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    L = 4.0
    r_min = 1.0
    r_max = 30.0
    seed = np.array([L, 0.0, 0.0], dtype=float)

    expected_lat = expected_dipole_footpoint_lat(L=L, r_min=r_min)

    # Use both_directions=True to trace the full field line
    try:
        from src.tracer.tracer import TracerConfig
        cfg = TracerConfig(
            r_inner=r_min, r_outer=r_max, max_steps=20000,
            both_directions=True,
        )
        result = trace_fn(seed, dipole_field_nT, cfg)
        pts = getattr(result, "trajectory", getattr(result, "points", None))
        if pts is None:
            pytest.fail("No trajectory in result")
    except ImportError:
        result = _call_trace(trace_fn, seed, dipole_field_nT, +1, r_min, r_max, 20000)
        pts = _as_trace_result(result).points

    # First and last points should be near r_min (footpoints)
    fp_first = pts[0]
    fp_last = pts[-1]

    lat_first = lat_rad(fp_first)
    lat_last = lat_rad(fp_last)

    # One should be positive, one negative (conjugate hemispheres)
    err_first = min(abs(lat_first - expected_lat), abs(lat_first + expected_lat))
    err_last = min(abs(lat_last - expected_lat), abs(lat_last + expected_lat))

    assert err_first <= 0.05, f"Footpoint 1 latitude error: {err_first:.4f} rad"
    assert err_last <= 0.05, f"Footpoint 2 latitude error: {err_last:.4f} rad"

    assert radius_re(fp_first) <= r_min + 0.1, f"Footpoint 1 radius: {radius_re(fp_first)}"
    assert radius_re(fp_last) <= r_min + 0.1, f"Footpoint 2 radius: {radius_re(fp_last)}"


def test_adaptive_step_shrinks_near_inner_boundary():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    L = 4.0
    r_min = 1.0
    r_max = 30.0
    seed = np.array([L, 0.0, 0.0], dtype=float)

    res = _as_trace_result(
        _call_trace(
            trace_fn,
            seed=seed,
            field_fn=dipole_field_nT,
            direction=+1,
            r_min=r_min,
            r_max=r_max,
            max_steps=20000,
        )
    )

    pts = res.points
    assert pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 10

    # If step sizes are provided, use them; otherwise infer from point-to-point distances.
    if res.hs is not None and len(res.hs) == pts.shape[0] - 1:
        hs = res.hs
    else:
        hs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)

    rs_mid = np.linalg.norm(0.5 * (pts[1:] + pts[:-1]), axis=1)

    near_mask = (rs_mid >= r_min) & (rs_mid <= r_min + 0.2)
    far_mask = (rs_mid >= 2.0) & (rs_mid <= 3.0)

    assert np.any(near_mask), "No steps found near inner boundary; cannot assess adaptivity."
    assert np.any(far_mask), "No steps found in far region; cannot assess adaptivity."

    h_near = float(np.median(hs[near_mask]))
    h_far = float(np.median(hs[far_mask]))

    assert h_near < h_far, f"Expected smaller steps near surface: near={h_near}, far={h_far}"


def test_terminates_on_inner_boundary_rmin():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    L = 3.0
    r_min = 1.0
    r_max = 30.0
    seed = np.array([L, 0.0, 0.0], dtype=float)

    res = _as_trace_result(
        _call_trace(
            trace_fn,
            seed=seed,
            field_fn=dipole_field_nT,
            direction=+1,
            r_min=r_min,
            r_max=r_max,
            max_steps=20000,
        )
    )
    r_final = radius_re(res.points[-1])
    assert abs(r_final - r_min) <= 0.1, f"Expected r near {r_min}, got {r_final}"


def test_terminates_on_outer_boundary_rmax_constant_field():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    r_min = 1.0
    r_max = 5.0
    seed = np.array([2.0, 0.0, 0.0], dtype=float)

    res = _as_trace_result(
        _call_trace(
            trace_fn,
            seed=seed,
            field_fn=constant_field_nT,
            direction=+1,
            r_min=r_min,
            r_max=r_max,
            max_steps=20000,
        )
    )
    r_final = radius_re(res.points[-1])
    assert abs(r_final - r_max) <= 0.2, f"Expected r near {r_max}, got {r_final}"


def test_max_steps_termination():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    # With a constant field, if max_steps is tiny, we should stop due to max_steps
    # (or at least return quickly). We accept either explicit status or simply
    # that the number of points is max_steps+1 (seed + steps) or less.
    r_min = 1.0
    r_max = 100.0
    seed = np.array([2.0, 0.0, 0.0], dtype=float)

    max_steps = 3
    res = _as_trace_result(
        _call_trace(
            trace_fn,
            seed=seed,
            field_fn=constant_field_nT,
            direction=+1,
            r_min=r_min,
            r_max=r_max,
            max_steps=max_steps,
        )
    )

    assert res.points.shape[0] <= max_steps + 1
    if res.status is not None:
        assert "max" in res.status.lower() or "step" in res.status.lower()


def test_arc_length_consistency_unit_field():
    tracer = _import_tracer_module()
    trace_fn, _ = _find_trace_callable(tracer)

    L = 4.0
    r_min = 1.0
    r_max = 30.0
    seed = np.array([L, 0.0, 0.0], dtype=float)

    res = _as_trace_result(
        _call_trace(
            trace_fn,
            seed=seed,
            field_fn=dipole_field_nT,
            direction=+1,
            r_min=r_min,
            r_max=r_max,
            max_steps=20000,
        )
    )

    pts = res.points
    assert pts.shape[0] >= 10

    dr = np.linalg.norm(pts[1:] - pts[:-1], axis=1)

    if res.hs is None or len(res.hs) != len(dr):
        # If the tracer does not expose h, we can only do a weaker check:
        # step lengths should not vary wildly for a well-controlled arc-length parameterization.
        # This still catches gross errors (e.g., integrating B instead of Bhat).
        ratio = float(np.max(dr) / max(np.min(dr), 1e-12))
        assert ratio < 50.0, f"Step lengths vary too much without hs available: max/min={ratio}"
        pytest.skip("Tracer does not expose step sizes; cannot compute ||dr||/h consistency.")
    else:
        eta = dr / res.hs
        mean_dev = float(np.mean(np.abs(eta - 1.0)))
        max_dev = float(np.max(np.abs(eta - 1.0)))
        assert mean_dev <= 1e-3, f"Mean |eta-1| too large: {mean_dev}"
        assert max_dev <= 1e-2, f"Max |eta-1| too large: {max_dev}"
