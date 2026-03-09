#!/usr/bin/env python3
"""
Download the authoritative T96 Fortran source code and extract empirical
coefficients for use by src/tsyganenko/t96.py.

Source
------
Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field
confined within a realistic magnetopause. J. Geophys. Res., 100(A4), 5599–5612.
https://doi.org/10.1029/94JA03193

Authoritative Fortran source:
  https://geo.phys.spbu.ru/~tsyganenko/modeling.html
  File: T96_01.f  (Fortran 77)

This script downloads the source, parses the DATA blocks, and saves the
coefficients as a NumPy .npz file.

Usage
-----
    python tools/download_t96_coeffs.py

Output
------
    src/tsyganenko/data/t96_coeffs.npz
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

# Primary URL for T96_01.f Fortran source
T96_FORTRAN_URL = "https://geo.phys.spbu.ru/~tsyganenko/T96_01.f"

# Alternative mirror (if primary is unavailable)
T96_FORTRAN_URL_ALT = (
    "https://raw.githubusercontent.com/tsssss/geopack/master/geopack/t96.f"
)

OUTPUT_DIR = Path(__file__).parent.parent / "src" / "tsyganenko" / "data"
OUTPUT_FILE = OUTPUT_DIR / "t96_coeffs.npz"

_MIN_SIZE = 10_000
_MAX_SIZE = 500_000


def download_fortran_source() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUTPUT_DIR / "T96_01.f"

    if dest.exists():
        size = dest.stat().st_size
        if _MIN_SIZE <= size <= _MAX_SIZE:
            print(f"Using cached Fortran source: {dest} ({size} bytes)")
            return dest
        print(f"Cached file size {size} outside expected range; re-downloading.")

    for url in (T96_FORTRAN_URL, T96_FORTRAN_URL_ALT):
        print(f"Downloading T96 Fortran source from:\n  {url}")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                content = resp.read()
            dest.write_bytes(content)
            size = len(content)
            print(f"Downloaded {size} bytes → {dest}")
            if size < _MIN_SIZE:
                print(
                    f"WARNING: Downloaded file is very small ({size} bytes).",
                    file=sys.stderr,
                )
            return dest
        except Exception as exc:
            print(f"  Failed ({exc}), trying next URL...", file=sys.stderr)

    raise RuntimeError(
        "Could not download T96 Fortran source from any URL.\n"
        "Please download T96_01.f manually from:\n"
        f"  {T96_FORTRAN_URL}\n"
        f"and place it at: {OUTPUT_DIR / 'T96_01.f'}"
    )


def parse_fortran_data_blocks(fortran_text: str) -> dict[str, list[float]]:
    """
    Parse Fortran DATA blocks and extract numeric coefficients.

    Returns dict mapping array name → list of float values.
    """
    lines = fortran_text.splitlines()
    joined_lines: list[str] = []
    current = ""
    for line in lines:
        is_comment = bool(line) and line[0] in ("C", "c", "!", "*")
        # Fortran 77 continuation: any non-blank, non-'0' in column 6
        is_cont = (len(line) >= 6) and (line[5] not in (" ", "0")) and (not is_comment)
        if is_cont:
            current += " " + line[6:].strip()
        else:
            if current:
                joined_lines.append(current)
            current = line[6:].strip() if len(line) > 6 else line.strip()
    if current:
        joined_lines.append(current)

    full_text = "\n".join(joined_lines)

    data_pattern = re.compile(
        r"\bDATA\s+([A-Za-z_][A-Za-z0-9_]*)\s*/([^/]+)/",
        re.IGNORECASE | re.DOTALL,
    )

    coeffs: dict[str, list[float]] = {}

    for match in data_pattern.finditer(full_text):
        name = match.group(1).upper()
        values_str = match.group(2).replace("D", "e").replace("d", "e")

        parsed: list[float] = []
        for token in re.split(r"[,\s]+", values_str):
            token = token.strip()
            if not token:
                continue
            rep = re.match(r"^(\d+)\*(.+)$", token)
            if rep:
                n = int(rep.group(1))
                try:
                    val = float(rep.group(2))
                except ValueError:
                    continue
                parsed.extend([val] * n)
            else:
                try:
                    parsed.append(float(token))
                except ValueError:
                    continue

        if parsed:
            coeffs.setdefault(name, []).extend(parsed)

    return coeffs


def save_coefficients(coeffs: dict[str, list[float]]) -> None:
    import numpy as np

    arrays = {k: np.array(v, dtype=np.float64) for k, v in coeffs.items()}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_FILE, **arrays)
    print(f"\nSaved {len(arrays)} coefficient arrays to: {OUTPUT_FILE}")


def main() -> None:
    fortran_file = download_fortran_source()
    print(f"\nParsing Fortran source: {fortran_file}")
    fortran_text = fortran_file.read_text(encoding="latin-1", errors="replace")

    coeffs = parse_fortran_data_blocks(fortran_text)
    if not coeffs:
        print(
            "WARNING: No DATA blocks found in Fortran source.",
            file=sys.stderr,
        )
        sys.exit(1)

    save_coefficients(coeffs)
    print("\nDone.")


if __name__ == "__main__":
    main()
