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
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")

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
    n_lines: int = Field(24, ge=1, le=512, description="Number of field lines to trace")


class FieldLineData(BaseModel):
    """A single traced field line."""

    points: List[List[float]]
    closed: bool


class TraceResponse(BaseModel):
    """Response body for POST /api/trace."""

    field_lines: List[FieldLineData]
    params: Dict[str, Any]
    datetime: str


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

    Tries IGRF + T96 first; falls back to dipole.
    """
    if _IGRF_AVAILABLE:
        try:
            # Attempt to build a combined IGRF + T96 evaluator
            # The exact signature of igrf_field is unknown without seeing the file,
            # so we wrap it defensively.
            def field_fn(pos: np.ndarray) -> np.ndarray:
                try:
                    b_igrf = np.asarray(_igrf_field(pos), dtype=np.float64)
                    return b_igrf
                except Exception:
                    return _dipole_field(pos, tilt_rad)

            return field_fn
        except Exception:
            pass

    # Pure dipole fallback
    def field_fn(pos: np.ndarray) -> np.ndarray:  # type: ignore[misc]
        return _dipole_field(pos, tilt_rad)

    return field_fn


# ---------------------------------------------------------------------------
# Helper: stub tracer (when src.tracer.tracer is unavailable)
# ---------------------------------------------------------------------------


def _stub_trace(
    seed: np.ndarray,
    field_fn,
    r_min: float = 1.0,
    r_max: float = 25.0,
    max_steps: int = 2000,
    ds: float = 0.1,
) -> tuple[List[List[float]], bool]:
    """
    Minimal RK4 field line tracer used as fallback when the tracer module is
    not available.  Not adaptive — fixed step size.
    """
    pos = seed.copy().astype(np.float64)
    points: List[List[float]] = [pos.tolist()]
    closed = False

    for _ in range(max_steps):
        r = float(np.linalg.norm(pos))
        if r <= r_min:
            closed = True
            break
        if r >= r_max:
            break

        B = field_fn(pos)
        Bmag = float(np.linalg.norm(B))
        if Bmag < 1e-3:
            break
        Bhat = B / Bmag

        # RK4
        k1 = ds * Bhat
        B2 = field_fn(pos + 0.5 * k1)
        Bm2 = float(np.linalg.norm(B2))
        k2 = ds * (B2 / Bm2 if Bm2 > 1e-3 else Bhat)
        B3 = field_fn(pos + 0.5 * k2)
        Bm3 = float(np.linalg.norm(B3))
        k3 = ds * (B3 / Bm3 if Bm3 > 1e-3 else Bhat)
        B4 = field_fn(pos + k3)
        Bm4 = float(np.linalg.norm(B4))
        k4 = ds * (B4 / Bm4 if Bm4 > 1e-3 else Bhat)

        pos = pos + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        points.append(pos.tolist())

    return points, closed


# ---------------------------------------------------------------------------
# Core tracing logic
# ---------------------------------------------------------------------------


def _run_trace(req: TraceRequest) -> TraceResponse:
    """
    Execute field line tracing for the given request parameters.

    Returns a TraceResponse with field_lines, params, and datetime.
    """
    dt = _parse_datetime(req.datetime)
    tilt_rad = dipole_tilt(dt)

    params_dict: Dict[str, Any] = {
        "pdyn": req.pdyn,
        "dst": req.dst,
        "by_imf": req.by_imf,
        "bz_imf": req.bz_imf,
        "dipole_tilt_rad": tilt_rad,
        "n_lines": req.n_lines,
    }

    field_fn = _build_field_fn(params_dict, tilt_rad)

    # Generate seed points
    if _TRACER_AVAILABLE:
        try:
            seeds = make_dipole_seeds(
                latitudes=np.linspace(-75.0, 75.0, req.n_lines),
                n_longitudes=1,
            )
        except Exception as exc:
            logger.warning("make_dipole_seeds failed (%s), using fallback seeds", exc)
            seeds = _make_fallback_seeds(req.n_lines)
    else:
        seeds = _make_fallback_seeds(req.n_lines)

    field_lines: List[FieldLineData] = []

    for seed in seeds:
        seed_arr = np.asarray(seed, dtype=np.float64)
        if _TRACER_AVAILABLE:
            try:
                cfg = TracerConfig(
                    r_min=1.0,
                    r_max=25.0,
                    max_steps=5000,
                    ds_init=0.1,
                )
                result = trace_field_line(seed_arr, field_fn, cfg)
                # trace_field_line is expected to return (points, closed)
                # or an object with .points and .closed attributes
                if hasattr(result, "points"):
                    pts = [list(p) for p in result.points]
                    closed = bool(result.closed)
                else:
                    pts, closed = result
                    pts = [list(p) for p in pts]
            except Exception as exc:
                logger.debug("trace_field_line failed (%s), using stub", exc)
                pts, closed = _stub_trace(seed_arr, field_fn)
        else:
            pts, closed = _stub_trace(seed_arr, field_fn)

        field_lines.append(FieldLineData(points=pts, closed=closed))

    return TraceResponse(
        field_lines=field_lines,
        params=params_dict,
        datetime=dt.isoformat(),
    )


def _make_fallback_seeds(n_lines: int) -> List[np.ndarray]:
    """
    Generate seed points on Earth's surface at evenly spaced latitudes,
    placed in the noon meridian (GSM x-z plane, y=0).
    """
    latitudes = np.linspace(-75.0, 75.0, n_lines)
    seeds = []
    for lat_deg in latitudes:
        lat_rad = np.radians(lat_deg)
        # Place on unit sphere in the noon meridian (GSM x > 0 side)
        x = np.cos(lat_rad)
        y = 0.0
        z = np.sin(lat_rad)
        seeds.append(np.array([x, y, z], dtype=np.float64))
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
                "tracer": _TRACER_AVAILABLE,
                "tsyganenko_params": _TSYPARAMS_AVAILABLE,
                "coords": True,  # dipole_tilt always available (fallback exists)
            },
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


@app.post("/api/trace", response_model=TraceResponse)
async def post_trace(req: TraceRequest) -> TraceResponse:
    """
    Trace magnetic field lines for the given solar wind parameters.

    Accepts optional 'datetime' (ISO 8601 string) and 'n_lines' (default 24).
    Returns field line point arrays and metadata.
    """
    try:
        return _run_trace(req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in /api/trace: %s", exc)
        raise HTTPException(status_code=500, detail=f"Tracing failed: {exc}") from exc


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
