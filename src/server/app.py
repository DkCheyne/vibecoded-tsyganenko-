"""
FastAPI backend for the GPU-accelerated Tsyganenko magnetosphere visualization.

Endpoints
---------
GET  /api/status          — server health and loaded model info
POST /api/trace           — trace field lines for given solar wind params
GET  /api/params/defaults — default quiet/storm parameter sets
WS   /ws/stream           — stream trace data as JSON when params change
GET  /                    — serve static frontend from src/web/dist/
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# FastAPI and related imports
# ---------------------------------------------------------------------------
try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI is required. Install with: pip install fastapi uvicorn"
    ) from exc

# ---------------------------------------------------------------------------
# Domain imports — each guarded so the server can start even if a module is
# not yet fully implemented.
# ---------------------------------------------------------------------------
try:
    from src.coords.transforms import dipole_tilt as _dipole_tilt

    def dipole_tilt(dt: datetime) -> float:
        return float(_dipole_tilt(dt))

except ImportError:
    logging.warning("src.coords.transforms not available — using zero dipole tilt fallback")

    def dipole_tilt(dt: datetime) -> float:  # type: ignore[misc]
        """Fallback: return 0 tilt when coords module is unavailable."""
        return 0.0


try:
    from src.tracer.tracer import TracerConfig, make_dipole_seeds, trace_field_line

    _TRACER_AVAILABLE = True
except ImportError:
    logging.warning("src.tracer.tracer not available — field line tracing will use stub")
    _TRACER_AVAILABLE = False
    TracerConfig = None  # type: ignore[assignment,misc]


try:
    from src.tsyganenko.params import TsyParams

    _TSYPARAMS_AVAILABLE = True
except ImportError:
    logging.warning("src.tsyganenko.params not available — using dict fallback")
    _TSYPARAMS_AVAILABLE = False
    TsyParams = None  # type: ignore[assignment,misc]


try:
    from src.igrf.igrf import igrf_field as _igrf_field

    _IGRF_AVAILABLE = True
except ImportError:
    logging.warning("src.igrf.igrf not available — using dipole fallback for field evaluation")
    _IGRF_AVAILABLE = False

try:
    from src.tsyganenko.t96_external import (
        build_total_field_fn as _build_t96_field_fn,
        is_available as _t96_external_available,
    )

    _T96_AVAILABLE = _t96_external_available()
    if not _T96_AVAILABLE:
        logging.warning("geopack not installed — T96 external field unavailable")
except ImportError:
    logging.warning("src.tsyganenko.t96_external not importable — T96 external field unavailable")
    _T96_AVAILABLE = False

try:
    from src.server.gpu_tracer import (
        is_available as _gpu_tracer_available,
        trace_batch_gpu,
        trace_batch_t96_gpu,
        GPUTracerConfig,
    )

    _GPU_TRACER = _gpu_tracer_available()
except ImportError:
    _GPU_TRACER = False
    trace_batch_t96_gpu = None  # type: ignore[assignment]
    logging.warning("GPU tracer not available — will use CPU tracer")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Tsyganenko Magnetosphere API",
    description="GPU-accelerated magnetospheric field line tracing backend.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Static frontend (optional — only mount if the dist directory exists)
# ---------------------------------------------------------------------------
_FRONTEND_DIR = Path(__file__).parent.parent / "web" / "dist"
if _FRONTEND_DIR.is_dir():
    # Serve built assets at the paths Vite emits (/assets/*, /favicon.ico, etc.)
    _assets_dir = _FRONTEND_DIR / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        """Serve the compiled frontend SPA."""
        index = _FRONTEND_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(status_code=404, detail="Frontend not built. Run: npm run build")

else:

    @app.get("/", include_in_schema=False)
    async def frontend_not_built() -> JSONResponse:
        """Placeholder when frontend has not been built yet."""
        return JSONResponse(
            {"message": "Frontend not built. Run: npm run build in src/web/"},
            status_code=200,
        )


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class TraceRequest(BaseModel):
    """Request body for POST /api/trace."""

    pdyn: float = Field(2.0, description="Solar wind dynamic pressure (nPa)")
    dst: float = Field(-20.0, description="Dst index (nT)")
    by_imf: float = Field(0.0, description="IMF By component in GSM (nT)")
    bz_imf: float = Field(-5.0, description="IMF Bz component in GSM (nT)")
    datetime: Optional[str] = Field(
        None,
        description="ISO 8601 UTC datetime string (e.g. '2024-06-21T12:00:00Z'). "
        "Defaults to current UTC time.",
    )
    n_lines: int = Field(48, ge=1, le=512, description="Number of field lines to trace")
    seed_preset: str = Field(
        "classic",
        description="Seed distribution preset: 'classic' | 'meridional' | 'cusp' | 'tail' | 'equatorial' | 'xz_plane' | 'yz_plane'",
    )


class FieldLineData(BaseModel):
    """A single traced field line."""

    points: List[List[float]]
    closed: bool


class TraceResponse(BaseModel):
    """Response body for POST /api/trace."""

    field_lines: List[FieldLineData]
    params: Dict[str, Any]
    datetime: str
    tilt_deg: float = 0.0
    n_closed: int = 0
    n_open: int = 0


# ---------------------------------------------------------------------------
# Helper: parse datetime
# ---------------------------------------------------------------------------


def _parse_datetime(dt_str: Optional[str]) -> datetime:
    """Parse an ISO 8601 string or return current UTC time."""
    if dt_str is None:
        return datetime.now(tz=timezone.utc)
    # Handle trailing 'Z' (Python < 3.11 fromisoformat doesn't accept it)
    cleaned = dt_str.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid datetime format '{dt_str}'. Use ISO 8601, e.g. '2024-06-21T12:00:00Z'.",
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# ---------------------------------------------------------------------------
# Helper: dipole field (fallback when IGRF/T96 not available)
# ---------------------------------------------------------------------------


def _dipole_field(pos: np.ndarray, tilt_rad: float = 0.0) -> np.ndarray:
    """
    Simple tilted dipole field in GSM coordinates.

    Parameters
    ----------
    pos : np.ndarray, shape (3,)
        Position in Earth radii (GSM).
    tilt_rad : float
        Dipole tilt angle in radians.

    Returns
    -------
    np.ndarray, shape (3,)
        Magnetic field in nT (approximate dipole).
    """
    x, y, z = pos
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    if r < 1e-6:
        return np.zeros(3)

    # Dipole axis in GSM: tilted from z toward x by tilt_rad
    m_x = np.sin(tilt_rad)
    m_y = 0.0
    m_z = np.cos(tilt_rad)

    # Dipole field: B = (3(m·r_hat)r_hat - m) / r^3  (in units where B0=1)
    # Earth's dipole moment ~ -30000 nT at surface (1 Re)
    B0 = -30000.0  # nT at 1 Re (negative because geographic south is magnetic north)

    r_hat = np.array([x, y, z]) / r
    m_dot_r = m_x * r_hat[0] + m_y * r_hat[1] + m_z * r_hat[2]
    m_vec = np.array([m_x, m_y, m_z])

    B = B0 / (r2 * r) * (3.0 * m_dot_r * r_hat - m_vec)
    return B


# ---------------------------------------------------------------------------
# Helper: build field function
# ---------------------------------------------------------------------------


def _build_field_fn(params: Dict[str, Any], tilt_rad: float):
    """
    Return a callable field_fn(pos) -> np.ndarray(3,) in nT.

    Strategy (ordered by preference):
      1. IGRF + real T96 external (geopack) — accurate solar-wind response
      2. IGRF only (no external field) — accurate internal, no storm response
      3. Parametric dipole + ad-hoc storm corrections — legacy fallback
    """
    ut = float(params.get("_ut_timestamp", 0.0))

    # ── Strategy 1: IGRF + real T96 external (geopack) ────────────────────
    if _T96_AVAILABLE and ut > 0:
        try:
            return _build_t96_field_fn(
                ut_timestamp=ut,
                pdyn=float(params.get("pdyn", 2.0)),
                dst=float(params.get("dst", 0.0)),
                by_imf=float(params.get("by_imf", 0.0)),
                bz_imf=float(params.get("bz_imf", 0.0)),
            )
        except Exception as exc:
            logger.warning("T96 field build failed (%s), falling back", exc)

    # ── Strategy 2: IGRF only ─────────────────────────────────────────────
    if _IGRF_AVAILABLE:
        try:
            def field_fn(pos: np.ndarray) -> np.ndarray:
                try:
                    b_igrf = np.asarray(_igrf_field(pos), dtype=np.float64)
                    return b_igrf
                except Exception:
                    return _dipole_field(pos, tilt_rad)

            return field_fn
        except Exception:
            pass

    # ── Strategy 3: parametric dipole + ad-hoc storm corrections ──────────
    dst = float(params.get("dst", 0.0))
    bz = float(params.get("bz_imf", 0.0))
    by = float(params.get("by_imf", 0.0))

    # Shue et al. 1998 standoff distance — where the magnetopause is
    pdyn = max(float(params.get("pdyn", 2.0)), 0.5)
    r_mp = 11.4 * pdyn ** (-1.0 / 6.6)

    def field_fn(pos: np.ndarray) -> np.ndarray:  # type: ignore[misc]
        B = _dipole_field(pos, tilt_rad)

        x = pos[0]
        r = float(np.linalg.norm(pos))
        if r < 1.01:
            return B

        # Dst: ring current perturbation. Gaussian-peaked at r~4.5 Re,
        # representing the partial ring current. The depression propagates
        # inward through the inner magnetosphere.
        if dst != 0.0:
            R_rc = 4.5
            # Gaussian envelope peaking at R_rc
            ring_env = np.exp(-((r - R_rc) ** 2) / 8.0)
            # Also a tail-like contribution: Dst depresses Bz broadly
            broad = 1.0 / (1.0 + (r / 8.0) ** 3) if r > 1.5 else 1.0
            B[2] += dst * (0.6 * ring_env + 0.4 * broad)

        # IMF penetration: sigmoid transition at the magnetopause.
        if r > r_mp * 0.4 and (bz != 0.0 or by != 0.0):
            sigma = 1.0 / (1.0 + np.exp(-(r - r_mp) / (r_mp * 0.12)))

            B[2] += bz * sigma
            B[1] += by * sigma

        # Tail current sheet: stretches the nightside field.
        # Driven by both Bz_IMF (reconnection) and Dst (storm energy).
        z = pos[2]
        tail_driver = abs(min(bz, 0.0)) + abs(min(dst, 0.0)) * 0.06
        if tail_driver > 0.1 and r > 3.0:
            nightside = max(0.0, -x / r)
            z_scale = 2.0
            sech2 = 1.0 / np.cosh(z / z_scale) ** 2
            tail_Bx = tail_driver * 1.5 * np.tanh(z / z_scale) * nightside
            tail_Bz = -tail_driver * 0.8 * sech2 * nightside
            dist_scale = min((r - 3.0) / 7.0, 1.0)
            B[0] += tail_Bx * dist_scale
            B[2] += tail_Bz * dist_scale

        return B

    return field_fn


# ---------------------------------------------------------------------------
# Helper: stub tracer (when src.tracer.tracer is unavailable)
# ---------------------------------------------------------------------------


def _stub_rk4_halfline(
    seed: np.ndarray,
    field_fn,
    sign: float,
    r_min: float = 1.0,
    r_max: float = 30.0,
    max_steps: int = 3000,
    ds: float = 0.08,
) -> tuple[List[List[float]], bool]:
    """Trace one half of a field line (single direction) using fixed-step RK4."""
    pos = seed.copy().astype(np.float64)
    points: List[List[float]] = []
    hit_inner = False

    for step in range(max_steps):
        B = field_fn(pos)
        Bmag = float(np.linalg.norm(B))
        if Bmag < 1e-6:
            break
        Bhat = sign * B / Bmag

        k1 = ds * Bhat
        B2 = field_fn(pos + 0.5 * k1)
        Bm2 = float(np.linalg.norm(B2))
        k2 = ds * (sign * B2 / Bm2 if Bm2 > 1e-6 else Bhat)
        B3 = field_fn(pos + 0.5 * k2)
        Bm3 = float(np.linalg.norm(B3))
        k3 = ds * (sign * B3 / Bm3 if Bm3 > 1e-6 else Bhat)
        B4 = field_fn(pos + k3)
        Bm4 = float(np.linalg.norm(B4))
        k4 = ds * (sign * B4 / Bm4 if Bm4 > 1e-6 else Bhat)

        pos = pos + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        points.append(pos.tolist())

        r = float(np.linalg.norm(pos))
        if r <= r_min:
            hit_inner = True
            break
        if r >= r_max:
            break

    return points, hit_inner


def _stub_trace(
    seed: np.ndarray,
    field_fn,
) -> tuple[List[List[float]], bool]:
    """
    Minimal RK4 field line tracer used as fallback.

    Traces both +B and -B directions from the seed and concatenates,
    producing a full field line from one footpoint to the other.
    """
    fwd_pts, fwd_inner = _stub_rk4_halfline(seed, field_fn, sign=+1.0)
    bwd_pts, bwd_inner = _stub_rk4_halfline(seed, field_fn, sign=-1.0)

    # Combine: backward(reversed) + seed + forward
    bwd_pts.reverse()
    all_pts = bwd_pts + [seed.tolist()] + fwd_pts
    closed = fwd_inner and bwd_inner
    return all_pts, closed


# ---------------------------------------------------------------------------
# Core tracing logic
# ---------------------------------------------------------------------------


def _run_trace(req: TraceRequest) -> TraceResponse:
    """
    Execute field line tracing for the given request parameters.

    Strategy (ordered by preference):
      0. GPU + T96 grid   — real IGRF+T96 field, all lines on GPU
                            (~1-3 s first call per param set; ~5 ms on cache hit)
      1. CPU adaptive RK45 — real IGRF+T96, scientific RK45 quality
                            (~135 ms for 48 lines using geopack serially)
      2. CPU stub RK4      — fallback fixed-step (parametric dipole)

    Returns a TraceResponse with field_lines, params, and datetime.
    """
    dt = _parse_datetime(req.datetime)
    tilt_rad = dipole_tilt(dt)
    ut = dt.timestamp()

    params_dict: Dict[str, Any] = {
        "pdyn": req.pdyn,
        "dst": req.dst,
        "by_imf": req.by_imf,
        "bz_imf": req.bz_imf,
        "dipole_tilt_rad": tilt_rad,
        "n_lines": req.n_lines,
        "_ut_timestamp": ut,
    }

    seeds = _make_fallback_seeds(req.n_lines, getattr(req, "seed_preset", "classic"))
    seeds_arr = np.array(seeds, dtype=np.float64)

    field_lines: List[FieldLineData] = []
    backend_used = "stub"

    # ── Strategy 0: GPU + precomputed T96 grid ────────────────────────────
    # Evaluates the real IGRF+T96 field on a 3-D grid using multiprocessing
    # (each subprocess owns its own geopack state — no serialisation).
    # The grid is uploaded to the GPU once and reused for all subsequent
    # traces with similar parameters.  GPU RK4 runs all N lines in parallel.
    if _GPU_TRACER and _T96_AVAILABLE and trace_batch_t96_gpu is not None and ut > 0:
        try:
            gpu_cfg = GPUTracerConfig(
                r_inner=1.0,
                r_outer=25.0,
                max_steps=500,    # ds=0.1 → 50 Re max path; covers r_outer=25 Re
                ds=0.1,
                both_directions=True,
            )
            gpu_results = trace_batch_t96_gpu(
                seeds_arr,
                ut_timestamp=ut,
                pdyn=req.pdyn,
                dst=req.dst,
                by_imf=req.by_imf,
                bz_imf=req.bz_imf,
                tilt_rad=tilt_rad,
                cfg=gpu_cfg,
            )
            if gpu_results:
                for gr in gpu_results:
                    if len(gr.points) >= 2:
                        field_lines.append(FieldLineData(points=gr.points, closed=gr.closed))
                backend_used = "gpu-t96-grid"
        except Exception as exc:
            logger.warning("GPU T96 grid tracer failed (%s), falling back to CPU", exc)
            field_lines = []

    # ── Strategy 1: CPU adaptive RK45 (Dormand-Prince) ────────────────────
    # Scientific-quality tolerances.  Adaptive stepper takes fewer, larger
    # steps in smooth regions (~920 pts for 48 lines vs ~4000 fixed-step).
    # Benchmarks: 48 lines ≈ 135 ms + geopack overhead ≈ 3.6 s on Ryzen 7.
    if not field_lines and _TRACER_AVAILABLE:
        field_fn = _build_field_fn(params_dict, tilt_rad)
        try:
            cfg = TracerConfig(
                r_inner=1.0,
                r_outer=25.0,
                max_steps=10_000,
                ds_init=0.05,
                ds_max=0.5,
                rtol=1e-6,
                atol=1e-6,
                both_directions=True,
            )
            for seed in seeds:
                seed_arr = np.asarray(seed, dtype=np.float64)
                result = trace_field_line(seed_arr, field_fn, cfg)
                pts = [list(p) for p in result.trajectory]
                if len(pts) >= 2:
                    r_first = float(np.linalg.norm(pts[0]))
                    r_last = float(np.linalg.norm(pts[-1]))
                    closed = r_first < 1.5 and r_last < 1.5
                else:
                    closed = False
                if len(pts) >= 2:
                    field_lines.append(FieldLineData(points=pts, closed=closed))
            backend_used = "cpu-rk45"
        except Exception as exc:
            logger.warning("CPU RK45 tracer failed (%s), falling back to stub", exc)
            field_lines = []

    # ── Strategy 2: CPU stub RK4 (last resort) ────────────────────────────
    if not field_lines:
        field_fn = _build_field_fn(params_dict, tilt_rad)
        for seed in seeds:
            seed_arr = np.asarray(seed, dtype=np.float64)
            pts, closed = _stub_trace(seed_arr, field_fn)
            if len(pts) >= 2:
                field_lines.append(FieldLineData(points=pts, closed=closed))
        backend_used = "cpu-stub"
        logger.info("Traced %d lines with CPU stub", len(field_lines))

    n_closed = sum(1 for fl in field_lines if fl.closed)
    params_dict["backend"] = backend_used
    return TraceResponse(
        field_lines=field_lines,
        params=params_dict,
        datetime=dt.isoformat(),
        tilt_deg=np.degrees(tilt_rad),
        n_closed=n_closed,
        n_open=len(field_lines) - n_closed,
    )


def _make_fallback_seeds(n_lines: int, preset: str = "classic") -> List[np.ndarray]:
    """
    Generate seed points just above Earth's surface for field line tracing.

    Presets
    -------
    classic     Full 3-D magnetosphere — inner to outer L-shells across all
                local times.  Best all-around view of the T96 model.
    meridional  Noon-midnight meridian (Y≈0).  Classic 2-D Tsyganenko cross-
                section showing compressed dayside vs. extended tail lobes.
    cusp        High-latitude dayside seeds emphasising the polar cusp and
                open / closed field line boundary.
    tail        Nightside + high-latitude seeds for magnetotail structure.
    """
    r = 1.05
    seeds: List[np.ndarray] = []

    if preset == "meridional":
        # Classic noon-midnight meridian cross-section
        # L-shells from L~2 (36°) to open field lines (82°), both noon and midnight
        lats = np.concatenate([
            np.linspace(36.0, 60.0, max(4, n_lines // 8)),   # inner closed (L~2-4)
            np.linspace(60.0, 75.0, max(4, n_lines // 8)),   # outer closed (L~4-15)
            np.linspace(75.0, 82.0, max(2, n_lines // 12)),  # polar cap / open
        ])
        for lat_deg in lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in [0.0, 180.0]:  # noon, midnight
                lr = np.radians(lon_deg)
                for hemi in [1.0, -1.0]:
                    seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), hemi * r * sl]))

    elif preset == "cusp":
        # Dayside high-latitude: cusp and polar cap boundary at all local times
        cusp_lats = np.linspace(72.0, 85.0, max(6, n_lines // 6))
        lons = np.linspace(-60.0, 60.0, max(4, n_lines // len(cusp_lats)), endpoint=False)
        for lat_deg in cusp_lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in lons:
                lr = np.radians(lon_deg)
                for hemi in [1.0, -1.0]:
                    seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), hemi * r * sl]))

    elif preset == "tail":
        # Nightside and high-latitude: tail lobes + plasma sheet
        tail_lats = np.concatenate([
            np.linspace(62.0, 75.0, max(4, n_lines // 6)),   # outer closed → tail lobe
            np.linspace(75.0, 83.0, max(3, n_lines // 8)),   # open polar cap
        ])
        lons = np.linspace(120.0, 240.0, max(4, n_lines // len(tail_lats)), endpoint=False)
        for lat_deg in tail_lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in lons:
                lr = np.radians(lon_deg)
                for hemi in [1.0, -1.0]:
                    seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), hemi * r * sl]))

    elif preset == "equatorial":
        # Seeds in the GSM equatorial plane (z=0).
        # Each seed traces a field line that crosses the equatorial plane
        # at that point — produces the classic equatorial cross-section view.
        # Radii span inner plasmasphere through outer magnetosphere.
        radii = np.concatenate([
            np.linspace(2.0, 5.0, max(3, n_lines // 8)),    # inner (L~2-5)
            np.linspace(5.0, 10.0, max(3, n_lines // 6)),   # outer radiation belts
            np.linspace(10.0, 18.0, max(2, n_lines // 8)),  # outer magnetosphere
        ])
        n_phi = max(4, n_lines // max(1, len(radii)))
        phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        for rad in radii:
            for phi in phis:
                seeds.append(np.array([rad * np.cos(phi), rad * np.sin(phi), 0.01]))

    elif preset == "xz_plane":
        # Noon-midnight cross-section: seeds at ionospheric footpoints on the
        # Earth's surface (r=1.2 Re) in the noon-midnight meridional plane.
        # Tracing outward produces the classic textbook magnetosphere profile.
        # More lines and denser coverage than the "meridional" preset.
        lats = np.concatenate([
            np.linspace(30.0, 60.0, max(5, n_lines // 6)),   # inner closed (L~1.3-4)
            np.linspace(60.0, 75.0, max(5, n_lines // 6)),   # outer closed (L~4-15)
            np.linspace(75.0, 83.0, max(3, n_lines // 8)),   # polar cap / open
        ])
        for lat_deg in lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in [0.0, 180.0]:    # noon (dayside) and midnight (tailside)
                lr = np.radians(lon_deg)
                for hemi in [1.0, -1.0]:    # north and south
                    seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), hemi * r * sl]))

    elif preset == "yz_plane":
        # Dawn-dusk cross-section: seeds in the Y-Z plane (lon=90° dusk, lon=270° dawn).
        # This plane is normal to the incoming solar wind (X-axis / GSM Sun direction).
        lats = np.concatenate([
            np.linspace(30.0, 60.0, max(5, n_lines // 6)),   # inner closed (L~1.3-4)
            np.linspace(60.0, 75.0, max(5, n_lines // 6)),   # outer closed (L~4-15)
            np.linspace(75.0, 83.0, max(3, n_lines // 8)),   # polar cap / open
        ])
        for lat_deg in lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in [90.0, 270.0]:   # dusk (+Y) and dawn (-Y)
                lr = np.radians(lon_deg)
                for hemi in [1.0, -1.0]:    # north and south
                    seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), hemi * r * sl]))

    else:
        # "classic" — full 3-D coverage across all local times
        # Three latitude bands covering inner, outer, and polar-cap shells
        inner_lats = np.linspace(36.0, 55.0, max(3, n_lines // 10))   # L~2–3, inner closed
        mid_lats   = np.linspace(55.0, 70.0, max(4, n_lines // 8))    # L~3–10, main closed
        outer_lats = np.linspace(70.0, 80.0, max(3, n_lines // 10))   # L~10–30, outer/open

        n_lon_inner = max(4, n_lines // (2 * (len(inner_lats) + len(mid_lats) + len(outer_lats))))
        lons_all    = np.linspace(0.0, 360.0, max(6, n_lon_inner * 2), endpoint=False)
        lons_few    = np.linspace(0.0, 360.0, max(4, n_lon_inner), endpoint=False)

        for lat_deg in inner_lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in lons_all:
                lr = np.radians(lon_deg)
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), r * sl]))
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), -r * sl]))

        for lat_deg in mid_lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in lons_all:
                lr = np.radians(lon_deg)
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), r * sl]))
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), -r * sl]))

        for lat_deg in outer_lats:
            lat_rad = np.radians(lat_deg)
            cl, sl = np.cos(lat_rad), np.sin(lat_rad)
            for lon_deg in lons_few:
                lr = np.radians(lon_deg)
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), r * sl]))
                seeds.append(np.array([r * cl * np.cos(lr), r * cl * np.sin(lr), -r * sl]))

    # Shuffle slightly to avoid systematic ordering then trim
    rng = np.random.default_rng(42)
    if len(seeds) > n_lines:
        idx = rng.choice(len(seeds), size=n_lines, replace=False)
        seeds = [seeds[i] for i in idx]
    elif len(seeds) == 0:
        seeds = [np.array([r, 0.0, 0.0])]

    return seeds


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------


@app.get("/api/status")
async def get_status() -> JSONResponse:
    """Return server health and loaded model info."""
    return JSONResponse(
        {
            "status": "ok",
            "models": {
                "igrf": _IGRF_AVAILABLE,
                "t96_external": _T96_AVAILABLE,
                "tracer": _TRACER_AVAILABLE,
                "tsyganenko_params": _TSYPARAMS_AVAILABLE,
                "coords": True,
            },
            "gpu_tracer": _GPU_TRACER,
            "version": "0.1.0",
            "gpu": _gpu_info(),
        }
    )


def _gpu_info() -> Dict[str, Any]:
    """Return GPU availability info."""
    try:
        import torch

        return {
            "torch_available": True,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        }
    except ImportError:
        return {"torch_available": False, "cuda_available": False}


async def _trace_async(req: TraceRequest) -> TraceResponse:
    """Run the CPU-bound trace in a thread pool to avoid blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _run_trace, req)


@app.post("/api/trace", response_model=TraceResponse)
async def post_trace(req: TraceRequest) -> TraceResponse:
    """
    Trace magnetic field lines for the given solar wind parameters.

    Accepts optional 'datetime' (ISO 8601 string) and 'n_lines' (default 24).
    Returns field line point arrays and metadata.
    """
    try:
        return await _trace_async(req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in /api/trace: %s", exc)
        raise HTTPException(status_code=500, detail=f"Tracing failed: {exc}") from exc


@app.get("/api/trace", response_model=TraceResponse)
async def get_trace(
    pdyn: float = 2.0,
    dst: float = -20.0,
    imf_by: float = 0.0,
    imf_bz: float = -5.0,
    by_imf: Optional[float] = None,
    bz_imf: Optional[float] = None,
    datetime: Optional[str] = None,
    n_lines: int = 48,
    seed_preset: str = "classic",
) -> TraceResponse:
    """GET variant — accepts query params with frontend-style field names. seed_preset: classic|meridional|cusp|tail|equatorial|xz_plane"""
    req = TraceRequest(
        pdyn=pdyn,
        dst=dst,
        by_imf=by_imf if by_imf is not None else imf_by,
        bz_imf=bz_imf if bz_imf is not None else imf_bz,
        datetime=datetime,
        n_lines=n_lines,
        seed_preset=seed_preset,
    )
    try:
        return await _trace_async(req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in GET /api/trace: %s", exc)
        raise HTTPException(status_code=500, detail=f"Tracing failed: {exc}") from exc


@app.get("/api/params")
async def get_realtime_params() -> JSONResponse:
    """
    Return current real-time solar wind parameters.

    Fetches from three NOAA SWPC JSON feeds in parallel:
      - DSCOVR plasma  (1-min, ~15 min latency) → Pdyn
      - DSCOVR mag     (1-min, ~15 min latency) → By, Bz IMF
      - Kyoto Dst      (1-hr,  ~1-6 hr latency) → actual Dst index

    Falls back to reasonable quiet-time defaults if all fetches fail.
    Dst falls back to the Bz proxy (Dst ≈ 7·Bz) only if the Kyoto feed fails.
    """
    now_iso = datetime.now(tz=timezone.utc).isoformat()

    try:
        import urllib.request

        plasma_url = "https://services.swpc.noaa.gov/products/solar-wind/plasma-2-hour.json"
        mag_url    = "https://services.swpc.noaa.gov/products/solar-wind/mag-2-hour.json"
        dst_url    = "https://services.swpc.noaa.gov/products/kyoto-dst.json"

        def _fetch_json(url: str) -> list:
            req = urllib.request.Request(url, headers={"User-Agent": "tsyganenko-viz/0.1"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode())

        loop = asyncio.get_running_loop()
        plasma_data, mag_data, dst_data = await asyncio.gather(
            loop.run_in_executor(None, _fetch_json, plasma_url),
            loop.run_in_executor(None, _fetch_json, mag_url),
            loop.run_in_executor(None, _fetch_json, dst_url),
            return_exceptions=True,
        )

        # ── Pdyn from plasma ───────────────────────────────────────────────
        # Format: [time_tag, density (n/cm³), speed (km/s), temperature]
        pdyn = 2.0
        if not isinstance(plasma_data, Exception):
            for row in reversed(plasma_data[1:]):
                try:
                    density = float(row[1])
                    speed   = float(row[2])
                    pdyn = 1.6726e-6 * density * speed * speed
                    break
                except (ValueError, TypeError, IndexError):
                    continue

        # ── IMF By, Bz from magnetometer ───────────────────────────────────
        # Format: [time_tag, Bx_gsm, By_gsm, Bz_gsm, lon, lat, Bt]
        imf_by = 0.0
        imf_bz = -2.0
        if not isinstance(mag_data, Exception):
            for row in reversed(mag_data[1:]):
                try:
                    imf_by = float(row[2])
                    imf_bz = float(row[3])
                    break
                except (ValueError, TypeError, IndexError):
                    continue

        # ── Dst from Kyoto WDC via NOAA (1-hr cadence, observed) ──────────
        # Format: [time_tag, dst]  — values are strings, may be None/'null'
        dst_source = "proxy"
        dst = min(0.0, imf_bz * 7.0)   # fallback proxy
        if not isinstance(dst_data, Exception):
            for row in reversed(dst_data[1:]):
                try:
                    val = row[1]
                    if val is None or str(val).strip() in ("", "null", "None"):
                        continue
                    dst = float(val)
                    dst_source = "Kyoto/NOAA"
                    break
                except (ValueError, TypeError, IndexError):
                    continue

        logger.info(
            "Real-time params: Pdyn=%.1f Dst=%.0f (%s) By=%.1f Bz=%.1f",
            pdyn, dst, dst_source, imf_by, imf_bz,
        )

        return JSONResponse({
            "pdyn":    round(pdyn, 2),
            "dst":     round(dst, 0),
            "imf_by":  round(imf_by, 2),
            "imf_bz":  round(imf_bz, 2),
            "datetime": now_iso,
            "source":  f"NOAA DSCOVR + Dst:{dst_source}",
        })

    except Exception as exc:
        logger.warning("Real-time fetch failed (%s), returning defaults", exc)
        return JSONResponse({
            "pdyn":    2.0,
            "dst":     -10.0,
            "imf_by":  0.0,
            "imf_bz":  -2.0,
            "datetime": now_iso,
            "source":  "fallback",
        })


@app.get("/api/params/defaults")
async def get_params_defaults() -> JSONResponse:
    """Return default quiet and storm parameter sets."""
    return JSONResponse(
        {
            "quiet": {
                "pdyn": 2.0,
                "dst": -10.0,
                "by_imf": 0.0,
                "bz_imf": 0.0,
                "description": "Quiet geomagnetic conditions",
            },
            "storm": {
                "pdyn": 8.0,
                "dst": -100.0,
                "by_imf": 5.0,
                "bz_imf": -15.0,
                "description": "Moderate geomagnetic storm conditions",
            },
            "extreme_storm": {
                "pdyn": 20.0,
                "dst": -300.0,
                "by_imf": 10.0,
                "bz_imf": -30.0,
                "description": "Extreme geomagnetic storm conditions",
            },
        }
    )


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

# Active WebSocket connections
_ws_connections: List[WebSocket] = []


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    """
    WebSocket endpoint that streams field line trace data.

    The client sends JSON messages with the same fields as TraceRequest.
    The server responds with TraceResponse JSON for each received message.
    On connection, sends an initial trace with default parameters.
    """
    await websocket.accept()
    _ws_connections.append(websocket)
    logger.info("WebSocket client connected. Total: %d", len(_ws_connections))

    try:
        # Send initial trace with default quiet params
        initial_req = TraceRequest()
        try:
            result = _run_trace(initial_req)
            await websocket.send_text(result.model_dump_json())
        except Exception as exc:
            logger.warning("Initial WS trace failed: %s", exc)
            await websocket.send_json({"error": str(exc)})

        # Listen for parameter updates from the client
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=60.0)
            except asyncio.TimeoutError:
                # Send a keepalive ping
                await websocket.send_json({"type": "ping"})
                continue

            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                await websocket.send_json({"error": f"Invalid JSON: {exc}"})
                continue

            # Skip ping/pong messages from client
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            try:
                req = TraceRequest(**data)
                result = _run_trace(req)
                await websocket.send_text(result.model_dump_json())
            except Exception as exc:
                logger.warning("WS trace failed: %s", exc)
                await websocket.send_json({"error": str(exc)})

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
    finally:
        if websocket in _ws_connections:
            _ws_connections.remove(websocket)
        logger.info("WebSocket connections remaining: %d", len(_ws_connections))
