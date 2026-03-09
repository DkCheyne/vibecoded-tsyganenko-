"""
Tsyganenko T96 external magnetic field model.

NOTE: This module currently implements a *structural approximation* (dipole +
simple ring/tail terms) as a placeholder until authoritative T96 coefficients
are downloaded and wired in. It must still obey project conventions:
- GSM coordinates
- nT units
- float64 everywhere
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .params import TsyParams


def t96_field(positions: np.ndarray, params: TsyParams) -> np.ndarray:
    """
    CPU structural approximation of the T96 field.

    Parameters
    ----------
    positions : ndarray, shape (N, 3)
        Positions in GSM [Re].
    params : TsyParams
        Model input parameters.

    Returns
    -------
    B : ndarray, shape (N, 3), dtype float64
        Magnetic field [nT] in GSM.
    """
    warnings.warn(
        "t96_field(): using structural approximation (not full T96 coefficients)",
        RuntimeWarning,
        stacklevel=2,
    )
    return _t96_structural(positions, params)


def _t96_structural(positions: np.ndarray, params: TsyParams) -> np.ndarray:
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")

    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    # Avoid singularity at r=0 (not physically meaningful anyway)
    r = np.maximum(r, 1e-9)
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2

    # --- Dipole field ---
    # GSM convention: at subsolar equator (x>0, z=0) the dipole contribution has Bz > 0.
    # For a dipole moment m along +Z, the dipole field is:
    #   B = M * (3 (m·r) r / r^5 - m / r^3)
    # With r along +X at equator: m·r = 0 => B = -M m / r^3 => Bz = -M/r^3.
    # Therefore to get Bz>0 at (x>0,z=0), we must use m along -Z (mz = -cos(psi)).
    psi = float(params.dipole_tilt)
    mx = float(np.sin(psi))
    mz = float(-np.cos(psi))
    M = 30900.0  # nT·Re^3 (structural placeholder magnitude)

    m_dot_r = mx * x + mz * z
    Bx_d = M * (3.0 * m_dot_r * x / r5 - mx / r3)
    By_d = M * (3.0 * m_dot_r * y / r5)
    Bz_d = M * (3.0 * m_dot_r * z / r5 - mz / r3)

    # --- Ring current (very rough) ---
    # Dst is typically negative during storms; ring current depresses Bz near Earth.
    # So contribution should be ~ (Dst) * positive factor (i.e., negative when Dst<0).
    scale_rc = float(params.dst * 0.1)
    r_ring = 4.0
    falloff_rc = r_ring**3 / np.maximum(r**3, r_ring**3)
    Bz_rc = scale_rc * falloff_rc

    # --- Tail current (very rough) ---
    amp_tail = float(2.0 * np.sqrt(max(params.pdyn, 0.0)))
    D = 1.0
    tail_mask = (x < -5.0).astype(np.float64)
    Bz_tail = amp_tail * np.tanh(z / D) * tail_mask * np.exp(-r / 30.0)

    # --- Partial ring current (By_IMF = 0 → zero) ---
    by_imf = float(params.by_imf)
    if by_imf != 0.0:
        scale_prc = float(by_imf * 0.05 * abs(params.dst) / 50.0)
        falloff_prc = np.exp(-r / 8.0)
        By_prc = scale_prc * (y / np.maximum(r, 0.1)) * falloff_prc
    else:
        By_prc = np.zeros_like(y)

    Bx = Bx_d
    By = By_d + By_prc
    Bz = Bz_d + Bz_rc + Bz_tail

    return np.stack([Bx, By, Bz], axis=1)


# ---------------------------------------------------------------------------
# Public API — GPU path (PyTorch)
# ---------------------------------------------------------------------------


def t96_field_gpu(
    positions: np.ndarray,
    params: TsyParams,
    device: str | None = None,
) -> np.ndarray:
    """
    GPU-accelerated T96 field evaluation using PyTorch.

    CPU→GPU→CPU pipeline:
      1. Prepare inputs as NumPy arrays (CPU)
      2. Transfer to GPU as float64 tensors
      3. Evaluate field using tensor operations
      4. Transfer result back to CPU as NumPy
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for GPU evaluation. Install with: pip install torch"
        ) from exc

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dev = torch.device(device)
    positions = np.asarray(positions, dtype=np.float64)

    pos_t = torch.tensor(positions, dtype=torch.float64, device=dev)
    B_t = _t96_structural_torch(pos_t, params)
    return B_t.cpu().numpy()


def _t96_structural_torch(
    pos: "torch.Tensor",
    params: TsyParams,
) -> "torch.Tensor":
    """PyTorch tensor implementation mirroring _t96_structural()."""
    import torch

    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    r2 = x**2 + y**2 + z**2
    r = torch.sqrt(r2)
    r = torch.clamp(r, min=1e-9)
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2

    # Dipole (same sign convention as CPU)
    psi = float(params.dipole_tilt)
    mx = float(np.sin(psi))
    mz = float(-np.cos(psi))
    M = 30900.0  # nT·Re^3

    m_dot_r = mx * x + mz * z
    Bx_d = M * (3.0 * m_dot_r * x / r5 - mx / r3)
    By_d = M * (3.0 * m_dot_r * y / r5)
    Bz_d = M * (3.0 * m_dot_r * z / r5 - mz / r3)

    # Ring current sign (same as CPU)
    scale_rc = float(params.dst * 0.1)
    r_ring = 4.0
    falloff_rc = r_ring**3 / torch.clamp(r**3, min=r_ring**3)
    Bz_rc = scale_rc * falloff_rc

    # Tail current
    amp_tail = float(2.0 * np.sqrt(max(params.pdyn, 0.0)))
    D = 1.0
    tail_mask = (x < -5.0).to(torch.float64)
    Bz_tail = amp_tail * torch.tanh(z / D) * tail_mask * torch.exp(-r / 30.0)

    # Partial ring current
    by_imf = float(params.by_imf)
    if by_imf != 0.0:
        scale_prc = float(by_imf * 0.05 * abs(params.dst) / 50.0)
        falloff_prc = torch.exp(-r / 8.0)
        By_prc = scale_prc * (y / torch.clamp(r, min=0.1)) * falloff_prc
    else:
        By_prc = torch.zeros_like(y)

    Bx = Bx_d
    By = By_d + By_prc
    Bz = Bz_d + Bz_rc + Bz_tail

    return torch.stack([Bx, By, Bz], dim=1)
