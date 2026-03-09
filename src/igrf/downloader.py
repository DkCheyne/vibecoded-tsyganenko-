"""
Download the IGRF-13 coefficient file from the official IAGA/NOAA source.

Authoritative URL
-----------------
https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt

Citation
--------
Alken, P., et al. (2021). International Geomagnetic Reference Field:
the thirteenth generation. Earth, Planets and Space, 73, 49.
https://doi.org/10.1186/s40623-020-01288-x

Expected format
---------------
Fixed-width ASCII with a header block followed by coefficient rows:
  g/h  n  m  1900.0  1905.0  ...  2020.0  2020-25
Each row gives one Gauss coefficient (g or h) for degree n, order m
across all epochs.  The last column is the secular variation (SV)
for the 2020–2025 interval.

Usage
-----
    python -m src.igrf.downloader
or
    from src.igrf.downloader import download_igrf13
    path = download_igrf13()
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IGRF13_URL = "https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt"

# SHA-256 of the file as published by NOAA (verify after download).
# This is the checksum of the canonical file; update if NOAA re-publishes.
# To recompute: sha256sum igrf13coeffs.txt
IGRF13_SHA256 = None  # Set to None to skip checksum verification

# Default local path
_DEFAULT_DATA_DIR = Path(__file__).parent / "data"
_DEFAULT_FILENAME = "igrf13coeffs.txt"


def download_igrf13(
    dest_dir: Path | str | None = None,
    filename: str = _DEFAULT_FILENAME,
    force: bool = False,
) -> Path:
    """
    Download the IGRF-13 coefficient file if not already present.

    Parameters
    ----------
    dest_dir : Path or str, optional
        Directory to save the file.  Defaults to ``src/igrf/data/``.
    filename : str
        Local filename.
    force : bool
        Re-download even if the file already exists.

    Returns
    -------
    Path
        Absolute path to the downloaded file.
    """
    if dest_dir is None:
        dest_dir = _DEFAULT_DATA_DIR
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    if dest_path.exists() and not force:
        log.info("IGRF-13 coefficients already present at %s", dest_path)
        return dest_path

    log.info("Downloading IGRF-13 coefficients from %s …", IGRF13_URL)
    try:
        urllib.request.urlretrieve(IGRF13_URL, dest_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download IGRF-13 coefficients from {IGRF13_URL}: {exc}"
        ) from exc

    log.info("Saved to %s (%d bytes)", dest_path, dest_path.stat().st_size)

    if IGRF13_SHA256 is not None:
        _verify_checksum(dest_path, IGRF13_SHA256)

    return dest_path


def _verify_checksum(path: Path, expected_sha256: str) -> None:
    """Verify SHA-256 checksum of a downloaded file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"Checksum mismatch for {path}:\n"
            f"  expected: {expected_sha256}\n"
            f"  actual:   {actual}"
        )
    log.info("Checksum OK: %s", actual)


def get_default_path() -> Path:
    """Return the default path where the IGRF-13 file is expected."""
    return _DEFAULT_DATA_DIR / _DEFAULT_FILENAME


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    path = download_igrf13()
    print(f"IGRF-13 coefficients available at: {path}")
