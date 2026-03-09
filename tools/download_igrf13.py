#!/usr/bin/env python3
"""
Download the IGRF-13 coefficient file from the official NOAA/IAGA server.

Source
------
URL  : https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt
Ref  : Alken, P., et al. (2021). International Geomagnetic Reference Field:
       the thirteenth generation. Earth, Planets and Space, 73, 49.
       https://doi.org/10.1186/s40623-020-01288-x

Usage
-----
    python tools/download_igrf13.py
    python tools/download_igrf13.py --dest /custom/path/igrf13coeffs.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

IGRF13_URL = "https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt"

# Default destination (relative to repo root)
DEFAULT_DEST = Path(__file__).parent.parent / "src" / "igrf" / "data" / "igrf13coeffs.txt"


def download(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        print(f"File already exists: {dest}")
        print("Use --force to re-download.")
        return

    print(f"Downloading {url}")
    print(f"  → {dest}")
    urllib.request.urlretrieve(url, dest)

    size = dest.stat().st_size
    sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(f"Done. Size: {size:,} bytes")
    print(f"SHA-256: {sha256}")
    print()
    print("Citation:")
    print("  Alken, P., et al. (2021). International Geomagnetic Reference Field:")
    print("  the thirteenth generation. Earth, Planets and Space, 73, 49.")
    print("  https://doi.org/10.1186/s40623-020-01288-x")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download IGRF-13 coefficient file from NOAA/IAGA."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"Destination path (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists.",
    )
    args = parser.parse_args()

    try:
        download(IGRF13_URL, args.dest, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
