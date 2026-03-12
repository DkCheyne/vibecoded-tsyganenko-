"""
GPU-accelerated batch field line tracer using PyTorch.

Two tracing backends are provided:

1. trace_batch_gpu()  — parametric dipole field (fast, no geopack dep)
2. trace_batch_t96_gpu() — real IGRF+T96 field via precomputed 3-D grid

The T96 Grid strategy (trace_batch_t96_gpu):
  - Builds a regular 3-D field grid using Python multiprocessing.
    Each subprocess initialises geopack independently (no lock contention)
    and evaluates the real IGRF+T96 field at its assigned nodes.
  - Uploads the grid as a float32 GPU tensor (~2–20 MB depending on resolution).
  - Traces all N field lines in parallel on the GPU using fixed-step RK4 +
    trilinear interpolation into the grid.
  - Grid is cached; rebuilds only when parameters change beyond tolerance.

Performance (AMD RX 9070 XT / RDNA 4, Ryzen 7 5800X):
  - Grid build  :  ~1–3 s (first trace per parameter set, 8 processes)
  - GPU tracing : ~5–30 ms for 48–128 lines (all in parallel)
  - Cache hit   : ~5 ms  (grid already on GPU)
  Compared with CPU geopack: ~931 µs/call × ~3840 calls/trace ≈ 3.6 s
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional Numba JIT kernels — orders of magnitude faster than numpy loops
# for small N when Python per-call overhead dominates.
# cache=True writes compiled objects to __pycache__ so restarts skip recompile.
# ---------------------------------------------------------------------------
try:
    import numba as _numba

    @_numba.njit(cache=True, fastmath=True)
    def _eval_field_nb(
        gT: np.ndarray,          # (3, NX, NY, NZ) float64
        x: float, y: float, z: float,
        nx: int, ny: int, nz: int,
        sx: float, sy: float, sz: float,
        x0: float, y0: float, z0: float,
        r_blend: float,
        tilt_sin: float, tilt_cos: float,
    ):
        """Single-point IGRF+T96 field from precomputed grid + dipole blend."""
        ix = max(0.0, min((x - x0) * sx, nx - 1.001))
        iy = max(0.0, min((y - y0) * sy, ny - 1.001))
        iz = max(0.0, min((z - z0) * sz, nz - 1.001))
        i0 = int(ix); i1 = min(i0 + 1, nx - 1)
        j0 = int(iy); j1 = min(j0 + 1, ny - 1)
        k0 = int(iz); k1 = min(k0 + 1, nz - 1)
        wx = ix - i0; wy = iy - j0; wz = iz - k0
        w000 = (1-wx)*(1-wy)*(1-wz); w100 = wx*(1-wy)*(1-wz)
        w010 = (1-wx)*wy*(1-wz);     w110 = wx*wy*(1-wz)
        w001 = (1-wx)*(1-wy)*wz;     w101 = wx*(1-wy)*wz
        w011 = (1-wx)*wy*wz;         w111 = wx*wy*wz
        Bx = (gT[0,i0,j0,k0]*w000 + gT[0,i1,j0,k0]*w100 +
              gT[0,i0,j1,k0]*w010 + gT[0,i1,j1,k0]*w110 +
              gT[0,i0,j0,k1]*w001 + gT[0,i1,j0,k1]*w101 +
              gT[0,i0,j1,k1]*w011 + gT[0,i1,j1,k1]*w111)
        By = (gT[1,i0,j0,k0]*w000 + gT[1,i1,j0,k0]*w100 +
              gT[1,i0,j1,k0]*w010 + gT[1,i1,j1,k0]*w110 +
              gT[1,i0,j0,k1]*w001 + gT[1,i1,j0,k1]*w101 +
              gT[1,i0,j1,k1]*w011 + gT[1,i1,j1,k1]*w111)
        Bz = (gT[2,i0,j0,k0]*w000 + gT[2,i1,j0,k0]*w100 +
              gT[2,i0,j1,k0]*w010 + gT[2,i1,j1,k0]*w110 +
              gT[2,i0,j0,k1]*w001 + gT[2,i1,j0,k1]*w101 +
              gT[2,i0,j1,k1]*w011 + gT[2,i1,j1,k1]*w111)
        # Near-Earth dipole blend
        r2 = x*x + y*y + z*z
        r = max(r2 ** 0.5, 1e-6)
        alpha = max(0.0, min((r - 1.0) / (r_blend - 1.0), 1.0))
        inv_r3 = 1.0 / (r2 * r)
        m_dot_r = (tilt_sin * x + tilt_cos * z) / r
        B0 = -30000.0
        Dx = B0 * inv_r3 * (3.0 * m_dot_r * x / r - tilt_sin)
        Dy = B0 * inv_r3 * (3.0 * m_dot_r * y / r)
        Dz = B0 * inv_r3 * (3.0 * m_dot_r * z / r - tilt_cos)
        return (Dx*(1-alpha) + Bx*alpha,
                Dy*(1-alpha) + By*alpha,
                Dz*(1-alpha) + Bz*alpha)

    @_numba.njit(cache=True, fastmath=True, parallel=True)
    def _trace_all_nb(
        seeds: np.ndarray,    # (N, 3) float64
        gT: np.ndarray,       # (3, NX, NY, NZ) float64
        nx: int, ny: int, nz: int,
        sx: float, sy: float, sz: float,
        x0: float, y0: float, z0: float,
        r_blend: float,
        tilt_sin: float, tilt_cos: float,
        sign: float,
        ds: float, max_steps: int,
        r_inner: float, r_outer: float,
    ):
        """
        Parallel JIT RK4 tracer — each field line runs independently on a
        separate thread (numba prange).  No Python overhead per step.
        """
        N = seeds.shape[0]
        traj = np.zeros((N, max_steps, 3), dtype=np.float64)
        step_counts = np.zeros(N, dtype=np.int32)

        for i in _numba.prange(N):
            x, y, z = seeds[i, 0], seeds[i, 1], seeds[i, 2]
            steps = 0
            for _ in range(max_steps):
                # k1
                bx, by, bz = _eval_field_nb(gT, x, y, z,
                    nx, ny, nz, sx, sy, sz, x0, y0, z0, r_blend, tilt_sin, tilt_cos)
                mag = max((bx*bx + by*by + bz*bz) ** 0.5, 1e-6)
                k1x = sign * ds * bx / mag
                k1y = sign * ds * by / mag
                k1z = sign * ds * bz / mag
                # k2
                bx, by, bz = _eval_field_nb(gT, x+0.5*k1x, y+0.5*k1y, z+0.5*k1z,
                    nx, ny, nz, sx, sy, sz, x0, y0, z0, r_blend, tilt_sin, tilt_cos)
                mag = max((bx*bx + by*by + bz*bz) ** 0.5, 1e-6)
                k2x = sign * ds * bx / mag
                k2y = sign * ds * by / mag
                k2z = sign * ds * bz / mag
                # k3
                bx, by, bz = _eval_field_nb(gT, x+0.5*k2x, y+0.5*k2y, z+0.5*k2z,
                    nx, ny, nz, sx, sy, sz, x0, y0, z0, r_blend, tilt_sin, tilt_cos)
                mag = max((bx*bx + by*by + bz*bz) ** 0.5, 1e-6)
                k3x = sign * ds * bx / mag
                k3y = sign * ds * by / mag
                k3z = sign * ds * bz / mag
                # k4
                bx, by, bz = _eval_field_nb(gT, x+k3x, y+k3y, z+k3z,
                    nx, ny, nz, sx, sy, sz, x0, y0, z0, r_blend, tilt_sin, tilt_cos)
                mag = max((bx*bx + by*by + bz*bz) ** 0.5, 1e-6)
                k4x = sign * ds * bx / mag
                k4y = sign * ds * by / mag
                k4z = sign * ds * bz / mag

                x += (k1x + 2*k2x + 2*k3x + k4x) / 6.0
                y += (k1y + 2*k2y + 2*k3y + k4y) / 6.0
                z += (k1z + 2*k2z + 2*k3z + k4z) / 6.0
                traj[i, steps, 0] = x
                traj[i, steps, 1] = y
                traj[i, steps, 2] = z
                steps += 1

                r = (x*x + y*y + z*z) ** 0.5
                if r <= r_inner or r >= r_outer:
                    break

            step_counts[i] = steps

        return traj, step_counts

    _NUMBA_AVAILABLE = True
    logger.info("Numba %s JIT tracer available — warming up in background…", _numba.__version__)

    def _numba_warmup() -> None:
        """Fire a tiny dummy trace to trigger JIT compilation at server startup.

        With cache=True, numba writes compiled code to __pycache__ so future
        server restarts skip the ~25 s compilation step entirely.  This warmup
        runs in a background thread so it doesn't block the startup sequence.
        """
        import threading as _threading
        def _do():
            _t0 = time.perf_counter()
            try:
                _gT = np.zeros((3, 4, 4, 4), dtype=np.float64)
                _gT[2] = -30000.0           # crude dipole seed so field is non-zero
                _seeds = np.array([[3.0, 0.0, 0.0]], dtype=np.float64)
                _trace_all_nb(
                    _seeds, _gT, 4, 4, 4,
                    1.0, 1.0, 1.0,
                    -2.0, -2.0, -2.0,
                    4.0, 0.0, 1.0,
                    1.0, 0.1, 5, 1.0, 10.0,
                )
                logger.info(
                    "Numba JIT warmup done in %.1f s (compiled + cached)",
                    time.perf_counter() - _t0,
                )
            except Exception as _e:
                logger.warning("Numba JIT warmup failed: %s", _e)

        _threading.Thread(target=_do, daemon=True, name="numba-warmup").start()

    _numba_warmup()

except ImportError:
    _NUMBA_AVAILABLE = False
    logger.info("Numba not available — using scipy/numpy tracer")

try:
    import torch

    _TORCH_GPU = torch.cuda.is_available()
    if _TORCH_GPU:
        _DEVICE = torch.device("cuda")
        logger.info("GPU tracer: using %s", torch.cuda.get_device_name(0))
    else:
        _DEVICE = torch.device("cpu")
        logger.info("GPU tracer: no GPU, falling back to CPU torch")
except ImportError:
    _TORCH_GPU = False
    _DEVICE = None
    torch = None  # type: ignore[assignment]


def is_available() -> bool:
    return _TORCH_GPU


@dataclass
class GPUTracerConfig:
    r_inner: float = 1.0
    r_outer: float = 25.0
    max_steps: int = 4000
    ds: float = 0.05
    both_directions: bool = True


@dataclass
class GPUTraceResult:
    points: List[List[float]]
    closed: bool


# ---------------------------------------------------------------------------
# Batched dipole field evaluation — runs entirely on GPU
# ---------------------------------------------------------------------------

def _dipole_field_batch(
    pos: torch.Tensor,
    tilt_sin: float,
    tilt_cos: float,
    dst: float,
    bz_imf: float,
    by_imf: float,
) -> torch.Tensor:
    """Vectorised tilted dipole + parametric perturbations.  (N, 3) -> (N, 3)"""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    r2 = x * x + y * y + z * z
    r = torch.sqrt(r2).clamp(min=1e-6)
    inv_r3 = 1.0 / (r2 * r)

    rh_x = x / r
    rh_y = y / r
    rh_z = z / r

    m_dot_r = tilt_sin * rh_x + tilt_cos * rh_z
    B0 = -30000.0

    Bx = B0 * inv_r3 * (3.0 * m_dot_r * rh_x - tilt_sin)
    By = B0 * inv_r3 * (3.0 * m_dot_r * rh_y)
    Bz = B0 * inv_r3 * (3.0 * m_dot_r * rh_z - tilt_cos)

    # Ring current (Dst): uniform inside R_rc, falls off as (R_rc/r)^3 outside
    if dst != 0.0:
        R_rc = 5.0
        dst_factor = torch.where(r <= R_rc, torch.ones_like(r), (R_rc / r) ** 3)
        inside = (r > 1.01).to(pos.dtype)
        Bz = Bz + dst * dst_factor * inside

    # IMF penetration: sigmoid transition at magnetopause (~10.5 Re for Pdyn=2)
    r_mp = 10.5
    if bz_imf != 0.0 or by_imf != 0.0:
        sigma = torch.sigmoid((r - r_mp) / (r_mp * 0.15))
        if bz_imf != 0.0:
            Bz = Bz + bz_imf * sigma
        if by_imf != 0.0:
            By = By + by_imf * sigma

    # Tail current sheet when southward IMF
    if bz_imf < 0:
        nightside = torch.clamp(-x / r, min=0.0)
        z_val = pos[:, 2]
        z_scale = 2.0
        tanh_z = torch.tanh(z_val / z_scale)
        sech2 = 1.0 / torch.cosh(z_val / z_scale) ** 2
        dist_scale = torch.clamp((r - 3.0) / 7.0, 0.0, 1.0)
        far = (r > 3.0).to(pos.dtype)
        Bx = Bx + abs(bz_imf) * 1.5 * tanh_z * nightside * dist_scale * far
        Bz = Bz - abs(bz_imf) * 0.8 * sech2 * nightside * dist_scale * far

    return torch.stack([Bx, By, Bz], dim=1)


# ---------------------------------------------------------------------------
# Batched RK4 integration loop (eager mode, no torch.compile)
# ---------------------------------------------------------------------------

def _trace_half_gpu(
    seeds_t: torch.Tensor,
    sign: float,
    cfg: GPUTracerConfig,
    tilt_sin: float,
    tilt_cos: float,
    dst: float,
    bz_imf: float,
    by_imf: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Trace N field lines in one direction on GPU.

    Returns (traj, step_counts, hit_inner).
    traj has shape (N, max_steps, 3), step_counts is (N,).
    """
    N = seeds_t.shape[0]
    device = seeds_t.device
    dtype = seeds_t.dtype
    ds = cfg.ds
    r_inner = cfg.r_inner
    r_outer = cfg.r_outer

    pos = seeds_t.clone()
    active = torch.ones(N, dtype=torch.bool, device=device)
    hit_inner = torch.zeros(N, dtype=torch.bool, device=device)

    traj = torch.zeros(N, cfg.max_steps, 3, dtype=dtype, device=device)
    step_counts = torch.zeros(N, dtype=torch.long, device=device)

    def field_fn(p: torch.Tensor) -> torch.Tensor:
        return _dipole_field_batch(p, tilt_sin, tilt_cos, dst, bz_imf, by_imf)

    def unit_B(p: torch.Tensor) -> torch.Tensor:
        B = field_fn(p)
        Bmag = torch.norm(B, dim=1, keepdim=True).clamp(min=1e-6)
        return sign * B / Bmag

    for step in range(cfg.max_steps):
        if not active.any():
            break

        # RK4
        k1 = ds * unit_B(pos)
        k2 = ds * unit_B(pos + 0.5 * k1)
        k3 = ds * unit_B(pos + 0.5 * k2)
        k4 = ds * unit_B(pos + k3)

        delta = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        mask = active.unsqueeze(1).to(dtype)
        pos = pos + delta * mask

        traj[:, step, :] = pos
        step_counts = step_counts + active.long()

        r = torch.norm(pos, dim=1)
        newly_inner = active & (r <= r_inner)
        newly_outer = active & (r >= r_outer)
        hit_inner = hit_inner | newly_inner
        active = active & ~newly_inner & ~newly_outer

    return traj, step_counts, hit_inner


# ---------------------------------------------------------------------------
# Public API — parametric dipole tracer
# ---------------------------------------------------------------------------

def trace_batch_gpu(
    seeds: np.ndarray,
    tilt_rad: float,
    cfg: Optional[GPUTracerConfig] = None,
    dst: float = 0.0,
    bz_imf: float = 0.0,
    by_imf: float = 0.0,
) -> List[GPUTraceResult]:
    """
    Trace multiple field lines on GPU in parallel.

    Uses float32 on GPU for compute (RDNA 4 FP32 >> FP64), converts
    results back to float64 for output.
    """
    if cfg is None:
        cfg = GPUTracerConfig()
    if torch is None:
        raise RuntimeError("PyTorch is required for GPU tracing")

    device = _DEVICE
    N = len(seeds)

    # Float32 for GPU compute — RDNA 4 has ~16x more FP32 throughput
    gpu_dtype = torch.float32 if _TORCH_GPU else torch.float64

    tilt_sin = float(np.sin(tilt_rad))
    tilt_cos = float(np.cos(tilt_rad))

    seeds_t = torch.tensor(seeds, dtype=gpu_dtype, device=device)
    seeds_cpu = seeds.astype(np.float64)

    common_args = dict(
        cfg=cfg,
        tilt_sin=tilt_sin,
        tilt_cos=tilt_cos,
        dst=dst,
        bz_imf=bz_imf,
        by_imf=by_imf,
    )

    if cfg.both_directions:
        fwd_traj, fwd_len, _ = _trace_half_gpu(seeds_t, +1.0, **common_args)
        bwd_traj, bwd_len, _ = _trace_half_gpu(seeds_t, -1.0, **common_args)
        if _TORCH_GPU:
            torch.cuda.synchronize()

        fwd_traj_cpu = fwd_traj.cpu().to(torch.float64).numpy()
        fwd_len_cpu = fwd_len.cpu().numpy()
        bwd_traj_cpu = bwd_traj.cpu().to(torch.float64).numpy()
        bwd_len_cpu = bwd_len.cpu().numpy()

        results = []
        for i in range(N):
            fwd_n = int(fwd_len_cpu[i])
            bwd_n = int(bwd_len_cpu[i])

            pts: List[List[float]] = []
            if bwd_n > 0:
                bwd_pts = bwd_traj_cpu[i, :bwd_n].tolist()
                bwd_pts.reverse()
                pts.extend(bwd_pts)

            pts.append(seeds_cpu[i].tolist())

            if fwd_n > 0:
                pts.extend(fwd_traj_cpu[i, :fwd_n].tolist())

            if len(pts) >= 2:
                r_first = float(np.linalg.norm(pts[0]))
                r_last = float(np.linalg.norm(pts[-1]))
                closed = r_first < 1.5 and r_last < 1.5
            else:
                closed = False

            results.append(GPUTraceResult(points=pts, closed=closed))

        return results

    else:
        fwd_traj, fwd_len, _ = _trace_half_gpu(seeds_t, +1.0, **common_args)
        if _TORCH_GPU:
            torch.cuda.synchronize()
        fwd_traj_cpu = fwd_traj.cpu().to(torch.float64).numpy()
        fwd_len_cpu = fwd_len.cpu().numpy()

        results = []
        for i in range(N):
            n = int(fwd_len_cpu[i])
            pts = [seeds_cpu[i].tolist()]
            if n > 0:
                pts.extend(fwd_traj_cpu[i, :n].tolist())
            results.append(GPUTraceResult(points=pts, closed=False))

        return results


# ===========================================================================
# T96 Grid — precomputed IGRF+T96 field, GPU trilinear interpolation
# ===========================================================================

# ---------------------------------------------------------------------------
# Persistent worker pool — spawn context avoids fork-from-asyncio deadlocks
# ---------------------------------------------------------------------------
#
# Problem: calling os.fork() from inside an asyncio/uvicorn thread is unsafe
# (locks held in other threads are inherited in locked state by the child,
# causing deadlocks).  'spawn' creates a fresh interpreter process that
# imports the module cleanly, avoiding this entirely.
#
# We keep a single persistent ProcessPoolExecutor so workers are initialised
# once (geopack import + init_igrf ≈ 500 ms per worker, paid only on the
# first grid build).  Subsequent builds reuse the warm workers.

# ---------------------------------------------------------------------------
# Worker pool — spawn context, lightweight worker module (no torch import)
# ---------------------------------------------------------------------------
#
# Why spawn + separate module:
#   fork() from a uvicorn/asyncio thread is unsafe (mutex-inheritance deadlock).
#   spawn is safe but each worker must import the calling module — if that
#   module imports torch/ROCm, startup costs ~4 s per worker × 8 = 32 s.
#   Solution: put the worker function in _t96_worker.py (no torch), so spawned
#   workers start in ~100 ms (geopack import only).
#
# Why persistent pool:
#   Workers run _t96_worker.initialize() once at startup (pre-imports geopack,
#   calls init_igrf).  Subsequent grid builds skip the import overhead entirely.

from src.server._t96_worker import initialize as _wk_init, eval_chunk as _geopack_eval_chunk

_worker_pool: Optional["ProcessPoolExecutor"] = None
_worker_pool_lock = threading.Lock()
_worker_pool_size: int = 0


def _get_worker_pool(n_workers: int) -> "ProcessPoolExecutor":
    """Return the persistent spawn worker pool, creating it on first call."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as _mp
    import atexit

    global _worker_pool, _worker_pool_size
    with _worker_pool_lock:
        if _worker_pool is None or _worker_pool_size != n_workers:
            if _worker_pool is not None:
                _worker_pool.shutdown(wait=False)
            ctx = _mp.get_context("spawn")
            _worker_pool = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_wk_init,   # imports geopack once per worker
            )
            _worker_pool_size = n_workers
            atexit.register(_worker_pool.shutdown, wait=False)
            logger.info("T96 worker pool: %d spawn workers (lightweight)", n_workers)
    return _worker_pool


# ---------------------------------------------------------------------------
# T96FieldGrid class
# ---------------------------------------------------------------------------

class T96FieldGrid:
    """
    IGRF + T96 external field precomputed on a regular 3-D GSM grid (numpy).

    Why numpy (not GPU tensor) for the grid?
    -----------------------------------------
    For small batches (N=48–128 lines), vectorised numpy RK4 tracing is
    MUCH faster than a Python loop over GPU tensor ops.  Each Python loop
    iteration on a GPU tensor costs ~1–2 ms (kernel-launch overhead on ROCm).
    A numpy trilinear interpolation for N=48 takes <0.05 ms.  So for 500
    integration steps:
      GPU tensor loop : 500 × 4 × 1.8 ms ≈ 3 600 ms  (measured: 27 s)
      Numpy loop      : 500 × 4 × 0.05 ms ≈  100 ms  (target)

    Grid domain and resolution
    --------------------------
    x : [-30, 15] Re   (dayside MP ~10 Re + tail ~30 Re)
    y : [-18, 18] Re
    z : [-18, 18] Re
    NX×NY×NZ = 30×24×24 = 17 280 nodes   (~1.5 Re resolution, 0.6 MB)

    Build time (Ryzen 7 5800X, 8 spawn workers, geopack ≈ 931 µs/call):
      Pool warm-up (first call only)  : ~3–5 s (workers import geopack)
      Grid evaluation (8 workers)     : ~2 s
      Subsequent traces (cache hit)   : ~100–200 ms (numpy RK4)
    vs. sequential geopack (no grid)  : ~4 s for 48 lines

    Near-Earth blend
    ----------------
    Inside r < R_BLEND Re the interpolated T96 field is blended with an
    analytical tilted dipole to handle the coarser grid resolution in the
    rapidly varying inner magnetosphere.
    """

    X_RANGE: tuple = (-30.0, 15.0)
    Y_RANGE: tuple = (-18.0, 18.0)
    Z_RANGE: tuple = (-18.0, 18.0)
    NX: int = 30
    NY: int = 24
    NZ: int = 24
    R_BLEND: float = 4.0

    def __init__(
        self,
        ut_timestamp: float,
        pdyn: float,
        dst: float,
        by_imf: float,
        bz_imf: float,
        tilt_rad: float,
        n_workers: int | None = None,
    ) -> None:
        import os

        self.ut_timestamp = ut_timestamp
        self.pdyn = pdyn
        self.dst = dst
        self.by_imf = by_imf
        self.bz_imf = bz_imf
        self.tilt_rad = tilt_rad
        self.tilt_sin = float(np.sin(tilt_rad))
        self.tilt_cos = float(np.cos(tilt_rad))

        n_workers = n_workers or min(os.cpu_count() or 4, 8)

        xs = np.linspace(*self.X_RANGE, self.NX, dtype=np.float32)
        ys = np.linspace(*self.Y_RANGE, self.NY, dtype=np.float32)
        zs = np.linspace(*self.Z_RANGE, self.NZ, dtype=np.float32)
        XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing='ij')
        points = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)

        n_total = len(points)
        chunk_size = max(256, (n_total + n_workers - 1) // n_workers)
        chunks = [
            (points[i: i + chunk_size], ut_timestamp, pdyn, dst, by_imf, bz_imf)
            for i in range(0, n_total, chunk_size)
        ]

        logger.info(
            "Building T96 grid %d×%d×%d=%d nodes, %d workers…",
            self.NX, self.NY, self.NZ, n_total, n_workers,
        )
        t0 = time.perf_counter()

        try:
            pool = _get_worker_pool(n_workers)
            chunk_results = list(pool.map(_geopack_eval_chunk, chunks))
        except Exception as exc:
            logger.warning("Worker pool failed (%s); evaluating inline (slow)", exc)
            chunk_results = [_geopack_eval_chunk(c) for c in chunks]

        elapsed = time.perf_counter() - t0
        logger.info("T96 grid built in %.2f s", elapsed)

        B_flat = np.concatenate(chunk_results, axis=0)           # (N, 3)
        # Store as float64 numpy array: (NX, NY, NZ, 3)
        self.grid: np.ndarray = B_flat.reshape(
            self.NX, self.NY, self.NZ, 3
        ).astype(np.float64)

        # Precompute scaling factors for fractional grid coordinates
        self._sx = (self.NX - 1) / (self.X_RANGE[1] - self.X_RANGE[0])
        self._sy = (self.NY - 1) / (self.Y_RANGE[1] - self.Y_RANGE[0])
        self._sz = (self.NZ - 1) / (self.Z_RANGE[1] - self.Z_RANGE[0])

        # Transposed grid (3, NX, NY, NZ) for fast scipy.ndimage.map_coordinates:
        # each component is a contiguous C array, so map_coordinates gets the
        # best cache behaviour and avoids repeated shape analysis.
        from scipy.ndimage import map_coordinates as _map_coordinates
        self._map_coordinates = _map_coordinates
        self._grid_T: np.ndarray = np.ascontiguousarray(
            self.grid.transpose(3, 0, 1, 2)   # (3, NX, NY, NZ)
        )

    def eval_batch_np(self, pos: np.ndarray) -> np.ndarray:
        """
        Vectorised trilinear interpolation for N positions using
        scipy.ndimage.map_coordinates (C-level, ~3× faster than numpy
        fancy-indexing for small N=48).

        Parameters
        ----------
        pos : (N, 3) float64, Re (GSM)

        Returns
        -------
        B   : (N, 3) float64, nT
        """
        ix = np.clip((pos[:, 0] - self.X_RANGE[0]) * self._sx, 0.0, self.NX - 1.001)
        iy = np.clip((pos[:, 1] - self.Y_RANGE[0]) * self._sy, 0.0, self.NY - 1.001)
        iz = np.clip((pos[:, 2] - self.Z_RANGE[0]) * self._sz, 0.0, self.NZ - 1.001)
        coords = np.stack([ix, iy, iz])   # (3, N)

        mc = self._map_coordinates
        gT = self._grid_T
        B_grid = np.stack([
            mc(gT[0], coords, order=1, mode='nearest'),
            mc(gT[1], coords, order=1, mode='nearest'),
            mc(gT[2], coords, order=1, mode='nearest'),
        ], axis=1)   # (N, 3)

        # Near-Earth blend: swap in analytical dipole inside R_BLEND
        r = np.sqrt((pos * pos).sum(axis=1))                         # (N,)
        alpha = np.clip((r - 1.0) / (self.R_BLEND - 1.0), 0.0, 1.0)[:, np.newaxis]
        B_dip = _dipole_batch_np(pos, self.tilt_sin, self.tilt_cos)
        return B_dip * (1.0 - alpha) + B_grid * alpha

    def matches(
        self,
        ut_timestamp: float,
        pdyn: float,
        dst: float,
        by_imf: float,
        bz_imf: float,
        dt_tol: float = 3600.0,
        dp_tol: float = 0.5,
        dd_tol: float = 5.0,
        db_tol: float = 1.0,
    ) -> bool:
        return (
            abs(ut_timestamp - self.ut_timestamp) <= dt_tol
            and abs(pdyn - self.pdyn) <= dp_tol
            and abs(dst - self.dst) <= dd_tol
            and abs(by_imf - self.by_imf) <= db_tol
            and abs(bz_imf - self.bz_imf) <= db_tol
        )


# ---------------------------------------------------------------------------
# Vectorised numpy helpers for CPU RK4 tracing
# ---------------------------------------------------------------------------

def _dipole_batch_np(pos: np.ndarray, tilt_sin: float, tilt_cos: float) -> np.ndarray:
    """Tilted dipole field at N positions.  pos: (N,3) → B: (N,3) nT."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    r2 = x*x + y*y + z*z
    r  = np.sqrt(r2).clip(min=1e-6)
    inv_r3 = 1.0 / (r2 * r)
    rh_x, rh_y, rh_z = x/r, y/r, z/r
    m_dot_r = tilt_sin * rh_x + tilt_cos * rh_z
    B0 = -30000.0
    Bx = B0 * inv_r3 * (3.0 * m_dot_r * rh_x - tilt_sin)
    By = B0 * inv_r3 * (3.0 * m_dot_r * rh_y)
    Bz = B0 * inv_r3 * (3.0 * m_dot_r * rh_z - tilt_cos)
    return np.stack([Bx, By, Bz], axis=1)


def _trace_half_np(
    seeds: np.ndarray,            # (N, 3) float64
    sign: float,
    grid: T96FieldGrid,
    ds: float = 0.1,
    max_steps: int = 500,
    r_inner: float = 1.0,
    r_outer: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fixed-step RK4 tracer, N field lines simultaneously.

    Uses the numba JIT kernel (_trace_all_nb) when numba is available.
    Each line runs independently in parallel (numba prange → thread pool).
    Falls back to a vectorised numpy loop if numba is absent.

    Returns
    -------
    traj        : (N, max_steps, 3)
    step_counts : (N,)
    """
    seeds_f = np.ascontiguousarray(seeds, dtype=np.float64)

    if _NUMBA_AVAILABLE:
        return _trace_all_nb(
            seeds_f, grid._grid_T,
            grid.NX, grid.NY, grid.NZ,
            grid._sx, grid._sy, grid._sz,
            float(grid.X_RANGE[0]), float(grid.Y_RANGE[0]), float(grid.Z_RANGE[0]),
            float(grid.R_BLEND),
            float(grid.tilt_sin), float(grid.tilt_cos),
            float(sign), float(ds), int(max_steps),
            float(r_inner), float(r_outer),
        )

    # ── Numpy fallback ────────────────────────────────────────────────────────
    N = seeds_f.shape[0]
    pos = seeds_f.copy()
    active = np.ones(N, dtype=np.float64)
    traj = np.zeros((N, max_steps, 3), dtype=np.float64)
    step_counts = np.zeros(N, dtype=np.int32)

    def unit_B(p: np.ndarray) -> np.ndarray:
        B = grid.eval_batch_np(p)
        Bmag = np.linalg.norm(B, axis=1, keepdims=True).clip(min=1e-6)
        return sign * B / Bmag

    for step in range(max_steps):
        if not np.any(active > 0.5):
            break
        k1 = ds * unit_B(pos)
        k2 = ds * unit_B(pos + 0.5 * k1)
        k3 = ds * unit_B(pos + 0.5 * k2)
        k4 = ds * unit_B(pos + k3)
        delta = (k1 + 2.0*k2 + 2.0*k3 + k4) / 6.0
        pos = pos + delta * active[:, np.newaxis]
        traj[:, step, :] = pos
        step_counts += (active > 0.5).astype(np.int32)
        r = np.linalg.norm(pos, axis=1)
        newly_done = (r <= r_inner) | (r >= r_outer)
        active[newly_done] = 0.0

    return traj, step_counts


# ---------------------------------------------------------------------------
# Grid cache
# ---------------------------------------------------------------------------

_t96_grid_cache: Optional[T96FieldGrid] = None
_t96_grid_lock = threading.Lock()


def get_or_build_t96_grid(
    ut_timestamp: float,
    pdyn: float,
    dst: float,
    by_imf: float,
    bz_imf: float,
    tilt_rad: float,
) -> Optional[T96FieldGrid]:
    """Return a cached T96FieldGrid, or build + cache a new one (thread-safe)."""
    global _t96_grid_cache

    with _t96_grid_lock:
        if (
            _t96_grid_cache is not None
            and _t96_grid_cache.matches(ut_timestamp, pdyn, dst, by_imf, bz_imf)
        ):
            return _t96_grid_cache

        try:
            _t96_grid_cache = T96FieldGrid(
                ut_timestamp=ut_timestamp,
                pdyn=pdyn,
                dst=dst,
                by_imf=by_imf,
                bz_imf=bz_imf,
                tilt_rad=tilt_rad,
            )
            return _t96_grid_cache
        except Exception as exc:
            logger.warning("T96 grid build failed: %s", exc)
            _t96_grid_cache = None
            return None


# ---------------------------------------------------------------------------
# Public API — T96 grid + vectorised numpy RK4
# ---------------------------------------------------------------------------

def trace_batch_t96_gpu(
    seeds: np.ndarray,
    ut_timestamp: float,
    pdyn: float,
    dst: float,
    by_imf: float,
    bz_imf: float,
    tilt_rad: float = 0.0,
    cfg: Optional[GPUTracerConfig] = None,
) -> Optional[List[GPUTraceResult]]:
    """
    Trace N field lines using precomputed IGRF+T96 grid + vectorised numpy RK4.

    Despite the "gpu" suffix (kept for API compatibility), the integration
    loop runs on the CPU with numpy for small N.  The GPU tensor loop was
    too slow for N=48 on ROCm (~1.8 ms per kernel dispatch × 1500 steps).

    First call (or parameter change): ~3–7 s (pool warm-up + grid build).
    Cache hit: ~100–300 ms (vectorised numpy RK4 only).
    vs. sequential geopack: ~4 s for 48 lines.

    Returns None on failure — caller should fall back to CPU geopack tracer.
    """
    if cfg is None:
        cfg = GPUTracerConfig()

    grid = get_or_build_t96_grid(ut_timestamp, pdyn, dst, by_imf, bz_imf, tilt_rad)
    if grid is None:
        return None

    seeds_f64 = seeds.astype(np.float64)

    fwd_traj, fwd_len = _trace_half_np(seeds_f64, +1.0, grid,
                                        cfg.ds, cfg.max_steps, cfg.r_inner, cfg.r_outer)
    bwd_traj, bwd_len = _trace_half_np(seeds_f64, -1.0, grid,
                                        cfg.ds, cfg.max_steps, cfg.r_inner, cfg.r_outer)

    results: List[GPUTraceResult] = []
    N = len(seeds)
    for i in range(N):
        pts: List[List[float]] = []
        bwd = bwd_traj[i, :int(bwd_len[i])].tolist()
        bwd.reverse()
        pts.extend(bwd)
        pts.append(seeds_f64[i].tolist())
        pts.extend(fwd_traj[i, :int(fwd_len[i])].tolist())

        if len(pts) >= 2:
            closed = (
                float(np.linalg.norm(pts[0])) < 1.5
                and float(np.linalg.norm(pts[-1])) < 1.5
            )
        else:
            closed = False
        results.append(GPUTraceResult(points=pts, closed=closed))

    return results
