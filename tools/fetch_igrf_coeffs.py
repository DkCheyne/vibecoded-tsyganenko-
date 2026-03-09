#!/usr/bin/env python3
"""
Downloader for the official IGRF coefficient files.

Sources:
    IGRF-14 (current, valid 1900–2030):
        https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt
        Alken, P., et al. (2025). International Geomagnetic Reference Field:
        the fourteenth generation. Earth, Planets and Space.

    IGRF-13 (legacy, valid 1900–2025):
        https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf13coeffs.txt
        Alken, P., et al. (2021). Earth, Planets and Space, 73, 49.

    IGRF-14 test/synthesis values:
        https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14synthetics.txt

Usage:
    python tools/fetch_igrf_coeffs.py                  # download IGRF-14
    python tools/fetch_igrf_coeffs.py --version 13     # download IGRF-13
    python tools/fetch_igrf_coeffs.py --synthetics      # download test values
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URLS = {
    "14": "https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt",
    "13": "https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf13coeffs.txt",
    "14-synth": "https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14synthetics.txt",
    "13-synth": "https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf13synthetics.txt",
}

DATA_DIR = Path(__file__).parent.parent / "data"


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n        → {dest} …", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        print(f"ERROR: download failed: {exc}", file=sys.stderr)
        sys.exit(1)

    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    size = dest.stat().st_size
    print(f"OK: {size:,} bytes  SHA-256: {digest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch IGRF coefficient files from NOAA.")
    ap.add_argument("--version", default="14", choices=["13", "14"],
                     help="IGRF generation (default: 14)")
    ap.add_argument("--synthetics", action="store_true",
                     help="Also download the synthesis/test-value file")
    ap.add_argument("--force", action="store_true",
                     help="Re-download even if file exists")
    args = ap.parse_args()

    coeff_url = URLS[args.version]
    coeff_dest = DATA_DIR / f"igrf{args.version}coeffs.txt"

    if coeff_dest.exists() and not args.force:
        print(f"Already exists: {coeff_dest}  (use --force to re-download)")
    else:
        fetch(coeff_url, coeff_dest)

    if args.synthetics:
        synth_url = URLS.get(f"{args.version}-synth")
        if synth_url:
            synth_dest = DATA_DIR / f"igrf{args.version}synthetics.txt"
            if synth_dest.exists() and not args.force:
                print(f"Already exists: {synth_dest}  (use --force to re-download)")
            else:
                fetch(synth_url, synth_dest)


if __name__ == "__main__":
    main()
