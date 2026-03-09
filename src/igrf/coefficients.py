"""
IGRF-13 coefficient loader and data container.

Downloads the official IGRF-13 coefficient file from NOAA/IAGA and parses it
into structured NumPy arrays.

Official source
---------------
URL  : https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt
Ref  : Alken, P., et al. (2021). International Geomagnetic Reference Field:
       the thirteenth generation. Earth, Planets and Space, 73, 49.
       https://doi.org/10.1186/s40623-020-01288-x

File format (fixed-width text)
-------------------------------
Lines beginning with '#' are comments.
The first non-comment line is a header row listing epoch years.
Subsequent rows have the form:
  g/h  n  m  c1  c2  c3 ... cN  sv
where g/h is the coefficient type, n is degree, m is order,
c1..cN are values at each epoch, and sv is the secular variation
for the final epoch.

Usage
-----
>>> from src.igrf.coefficients import load_igrf13, IGRFCoefficients
>>> coeffs = load_igrf13()          # uses cached file if present
>>> coeffs.n_max
13
>>> coeffs.epochs.shape
(27,)
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IGRF13_URL = "https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt"

# Default local cache path (next to this file, or overridden by env var)
_DEFAULT_CACHE_DIR = Path(__file__).parent / "data"
_DEFAULT_COEFF_FILE = _DEFAULT_CACHE_DIR / "igrf13coeffs.txt"

# Environment variable override
_ENV_COEFF_PATH = "IGRF13_COEFFS_PATH"


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class IGRFCoefficients:
    """
    Container for IGRF-13 Gauss coefficients.

    Attributes
    ----------
    n_max : int
        Maximum spherical harmonic degree (13 for IGRF-13).
    epochs : np.ndarray, shape (N_epochs,)
        Decimal years of each definitive epoch (e.g. 1900.0 … 2020.0).
    g : np.ndarray, shape (n_max+1, n_max+1, N_epochs)
        Gauss g coefficients (nT).  g[n, m, epoch_idx].
    h : np.ndarray, shape (n_max+1, n_max+1, N_epochs)
        Gauss h coefficients (nT).  h[n, m, epoch_idx].
    g_sv : np.ndarray, shape (n_max+1, n_max+1)
        Secular variation of g for the final epoch (nT/yr).
    h_sv : np.ndarray, shape (n_max+1, n_max+1)
        Secular variation of h for the final epoch (nT/yr).
    """

    n_max: int
    epochs: np.ndarray
    g: np.ndarray
    h: np.ndarray
    g_sv: np.ndarray
    h_sv: np.ndarray


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------


def download_igrf13(dest: Optional[Path] = None) -> Path:
    """
    Download the IGRF-13 coefficient file from NOAA/IAGA.

    Parameters
    ----------
    dest : Path, optional
        Destination file path.  Defaults to ``src/igrf/data/igrf13coeffs.txt``.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    if dest is None:
        dest = _DEFAULT_COEFF_FILE

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    log.info("Downloading IGRF-13 coefficients from %s → %s", IGRF13_URL, dest)
    urllib.request.urlretrieve(IGRF13_URL, dest)
    log.info("Download complete: %s (%d bytes)", dest, dest.stat().st_size)
    return dest


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _parse_igrf13_text(text: str) -> IGRFCoefficients:
    """
    Parse the IGRF-13 coefficient file text into an IGRFCoefficients object.

    Parameters
    ----------
    text : str
        Full text content of the igrf13coeffs.txt file.

    Returns
    -------
    IGRFCoefficients
    """
    lines = text.splitlines()

    # ------------------------------------------------------------------ #
    # Find header line (contains epoch years like 1900.0  1905.0 ...)     #
    # ------------------------------------------------------------------ #
    header_line: Optional[str] = None
    data_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # The header line starts with 'g/h' or 'c/s' or similar label
        # followed by 'n' and 'm' columns, then epoch years.
        # Heuristic: contains multiple float-like tokens ending in '.0'
        if header_line is None:
            # Check if this looks like a header (has 'n' and 'm' columns)
            tokens = stripped.split()
            # Header has tokens like: g/h n m 1900.0 1905.0 ... SV
            if len(tokens) > 5 and any(t.endswith(".0") for t in tokens):
                header_line = stripped
                continue
        data_lines.append(stripped)

    if header_line is None:
        raise ValueError(
            "Could not find header line in IGRF-13 coefficient file. "
            "Ensure the file was downloaded correctly from:\n  " + IGRF13_URL
        )

    # ------------------------------------------------------------------ #
    # Parse epoch years from header                                        #
    # ------------------------------------------------------------------ #
    header_tokens = header_line.split()
    # Format: g/h  n  m  1900.0  1905.0  ...  2020.0  SV
    # First 3 tokens are labels; last token is 'SV'; middle are epochs.
    epoch_tokens = []
    for tok in header_tokens[3:]:
        if tok.upper() == "SV":
            break
        try:
            epoch_tokens.append(float(tok))
        except ValueError:
            break

    epochs = np.array(epoch_tokens, dtype=np.float64)
    n_epochs = len(epochs)

    if n_epochs == 0:
        raise ValueError(
            "No epoch years found in IGRF-13 header line: " + header_line
        )

    # ------------------------------------------------------------------ #
    # Determine n_max from data                                            #
    # ------------------------------------------------------------------ #
    n_max = 0
    for line in data_lines:
        tokens = line.split()
        if len(tokens) < 3:
            continue
        try:
            n = int(tokens[1])
            n_max = max(n_max, n)
        except (ValueError, IndexError):
            continue

    if n_max == 0:
        raise ValueError("Could not determine n_max from IGRF-13 data lines.")

    # ------------------------------------------------------------------ #
    # Allocate arrays                                                      #
    # ------------------------------------------------------------------ #
    g = np.zeros((n_max + 1, n_max + 1, n_epochs), dtype=np.float64)
    h = np.zeros((n_max + 1, n_max + 1, n_epochs), dtype=np.float64)
    g_sv = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    h_sv = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Parse data rows                                                      #
    # ------------------------------------------------------------------ #
    for line in data_lines:
        tokens = line.split()
        # Minimum: gh_type, n, m, [n_epochs values], sv_value
        if len(tokens) < 3 + n_epochs + 1:
            # Some rows may be shorter (e.g. trailing whitespace lines)
            if len(tokens) < 4:
                continue

        try:
            gh_type = tokens[0].lower()  # 'g' or 'h'
            n = int(tokens[1])
            m = int(tokens[2])
        except (ValueError, IndexError):
            continue

        if gh_type not in ("g", "h"):
            continue
        if n < 0 or n > n_max or m < 0 or m > n:
            continue

        # Parse epoch values
        coeff_values = []
        sv_value = 0.0
        value_tokens = tokens[3:]

        for i, tok in enumerate(value_tokens):
            try:
                val = float(tok)
            except ValueError:
                continue
            if i < n_epochs:
                coeff_values.append(val)
            elif i == n_epochs:
                sv_value = val

        # Pad with zeros if fewer values than epochs (shouldn't happen)
        while len(coeff_values) < n_epochs:
            coeff_values.append(0.0)

        arr = np.array(coeff_values[:n_epochs], dtype=np.float64)

        if gh_type == "g":
            g[n, m, :] = arr
            g_sv[n, m] = sv_value
        else:
            h[n, m, :] = arr
            h_sv[n, m] = sv_value

    return IGRFCoefficients(
        n_max=n_max,
        epochs=epochs,
        g=g,
        h=h,
        g_sv=g_sv,
        h_sv=h_sv,
    )


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------


def load_igrf13(path: Optional[str | Path] = None) -> IGRFCoefficients:
    """
    Load IGRF-13 Gauss coefficients from a local file.

    If *path* is not given, the function checks (in order):

    1. The environment variable ``IGRF13_COEFFS_PATH``.
    2. The default cache location ``src/igrf/data/igrf13coeffs.txt``.

    If the file does not exist at the resolved path, it is downloaded
    automatically from the official NOAA/IAGA server.

    Parameters
    ----------
    path : str or Path, optional
        Explicit path to the ``igrf13coeffs.txt`` file.

    Returns
    -------
    IGRFCoefficients
        Parsed coefficient data.

    Raises
    ------
    FileNotFoundError
        If the file cannot be found and the download fails.
    ValueError
        If the file cannot be parsed.

    Examples
    --------
    >>> coeffs = load_igrf13()
    >>> coeffs.n_max
    13
    >>> coeffs.epochs[0]
    1900.0
    """
    # Resolve path
    if path is not None:
        coeff_path = Path(path)
    elif _ENV_COEFF_PATH in os.environ:
        coeff_path = Path(os.environ[_ENV_COEFF_PATH])
    else:
        coeff_path = _DEFAULT_COEFF_FILE

    # Download if missing
    if not coeff_path.exists():
        log.info(
            "IGRF-13 coefficient file not found at %s; downloading...", coeff_path
        )
        try:
            download_igrf13(coeff_path)
        except Exception as exc:
            raise FileNotFoundError(
                f"IGRF-13 coefficient file not found at '{coeff_path}' "
                f"and automatic download failed: {exc}\n"
                f"Run tools/download_igrf13.py or set {_ENV_COEFF_PATH}."
            ) from exc

    log.info("Loading IGRF-13 coefficients from %s", coeff_path)
    text = coeff_path.read_text(encoding="utf-8", errors="replace")
    return _parse_igrf13_text(text)


# ---------------------------------------------------------------------------
# Convenience: interpolate coefficients to a given decimal year
# ---------------------------------------------------------------------------


def interpolate_coefficients(
    coeffs: IGRFCoefficients,
    year: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Linearly interpolate (or extrapolate via SV) g and h to a given year.

    Parameters
    ----------
    coeffs : IGRFCoefficients
        Loaded IGRF-13 coefficients.
    year : float
        Target decimal year (e.g. 2023.5).

    Returns
    -------
    g_interp : np.ndarray, shape (n_max+1, n_max+1)
        Interpolated g coefficients (nT).
    h_interp : np.ndarray, shape (n_max+1, n_max+1)
        Interpolated h coefficients (nT).
    """
    epochs = coeffs.epochs
    last_epoch = epochs[-1]

    if year >= last_epoch:
        # Extrapolate using secular variation
        dt = year - last_epoch
        g_interp = coeffs.g[:, :, -1] + dt * coeffs.g_sv
        h_interp = coeffs.h[:, :, -1] + dt * coeffs.h_sv
    elif year <= epochs[0]:
        g_interp = coeffs.g[:, :, 0].copy()
        h_interp = coeffs.h[:, :, 0].copy()
    else:
        # Linear interpolation between bracketing epochs
        idx = np.searchsorted(epochs, year, side="right") - 1
        idx = int(np.clip(idx, 0, len(epochs) - 2))
        t0, t1 = epochs[idx], epochs[idx + 1]
        alpha = (year - t0) / (t1 - t0)
        g_interp = (1 - alpha) * coeffs.g[:, :, idx] + alpha * coeffs.g[:, :, idx + 1]
        h_interp = (1 - alpha) * coeffs.h[:, :, idx] + alpha * coeffs.h[:, :, idx + 1]

    return g_interp, h_interp
