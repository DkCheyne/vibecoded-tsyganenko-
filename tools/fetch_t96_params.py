#!/usr/bin/env python3
"""
Downloader stub for T96 Tsyganenko model parameters.

The T96 model coefficients are embedded in the original Fortran source code
(T96_01.f) available from Tsyganenko's website.  This script documents where
to obtain the authoritative source and how to extract the parameters.

Reference
---------
Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field
confined within a realistic magnetopause. J. Geophys. Res., 100(A4), 5599–5612.
https://doi.org/10.1029/94JA03193

Authoritative source
--------------------
The Geopack-2008 Fortran library and T96_01.f are available at:
  https://geo.phys.spbu.ru/~tsyganenko/modeling.html

The T96_01.f file contains the numerical coefficients as DATA statements.
These must be extracted manually and saved as a structured data file.

Instructions
------------
1. Download T96_01.f from the URL above.
2. Locate the DATA statements for the coefficient arrays (A, B, C, etc.).
3. Parse and save them using this script.

This script is a STUB — it documents the process but does NOT automatically
download the file because:
  (a) The Fortran source is not available at a stable machine-readable URL.
  (b) Parsing Fortran DATA statements requires manual verification.
  (c) The Scientific Data Rule prohibits fabricating coefficients.

TODO (implement_code task)
--------------------------
Once the Fortran source is obtained:
  1. Parse the DATA statements with a Fortran-to-Python converter.
  2. Validate against the published T96 test cases.
  3. Save as src/tsyganenko/data/t96_params.npz.
  4. Update T96Model._eval_ring_current() etc. to use the real coefficients.

Usage
-----
  python tools/fetch_t96_params.py [--fortran-source T96_01.f]
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Authoritative source information
# ---------------------------------------------------------------------------

T96_SOURCE_URL = "https://geo.phys.spbu.ru/~tsyganenko/modeling.html"
T96_FORTRAN_FILE = "T96_01.f"
T96_CITATION = (
    "Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field "
    "confined within a realistic magnetopause. "
    "J. Geophys. Res., 100(A4), 5599–5612. "
    "https://doi.org/10.1029/94JA03193"
)

OUTPUT_PATH = Path("src/tsyganenko/data/t96_params.npz")


def print_instructions() -> None:
    """Print manual download instructions."""
    print("=" * 70)
    print("T96 Parameter Downloader")
    print("=" * 70)
    print()
    print("The T96 model coefficients are embedded in the Fortran source code.")
    print()
    print("Citation:")
    print(f"  {T96_CITATION}")
    print()
    print("Source URL:")
    print(f"  {T96_SOURCE_URL}")
    print()
    print("Steps to obtain the T96 parameters:")
    print()
    print("  1. Visit the URL above in a browser.")
    print("  2. Download 'T96_01.f' (the T96 Fortran source code).")
    print("  3. Run this script with the downloaded file:")
    print(f"       python tools/fetch_t96_params.py --fortran-source {T96_FORTRAN_FILE}")
    print()
    print("The script will parse the Fortran DATA statements and save the")
    print(f"coefficients to: {OUTPUT_PATH}")
    print()
    print("Until this is done, T96Model operates in PLACEHOLDER mode.")
    print("=" * 70)


def parse_fortran_data_statements(fortran_path: Path) -> dict:
    """Parse T96 coefficient arrays from Fortran DATA statements.

    This is a STUB — the actual parsing logic must be implemented after
    manually inspecting the Fortran source to identify the coefficient arrays.

    Parameters
    ----------
    fortran_path : Path
        Path to the T96_01.f Fortran source file.

    Returns
    -------
    dict
        Dictionary of coefficient arrays.

    Raises
    ------
    NotImplementedError
        Always — this stub must be completed after obtaining the source.
    """
    raise NotImplementedError(
        "Fortran DATA statement parser not yet implemented.\n"
        "This requires manual inspection of T96_01.f to identify coefficient arrays.\n"
        f"Download T96_01.f from: {T96_SOURCE_URL}\n"
        f"Reference: {T96_CITATION}"
    )


def save_params(coeffs: dict, output_path: Path) -> None:
    """Save parsed T96 coefficients to a NumPy .npz file.

    Parameters
    ----------
    coeffs : dict
        Dictionary of coefficient arrays (from parse_fortran_data_statements).
    output_path : Path
        Output path for the .npz file.
    """
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **coeffs)
    print(f"Saved T96 parameters to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and parse T96 Tsyganenko model parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--fortran-source",
        type=Path,
        default=None,
        help=f"Path to the T96_01.f Fortran source file (download from {T96_SOURCE_URL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help=f"Output path for the .npz parameter file (default: {OUTPUT_PATH})",
    )
    args = parser.parse_args()

    if args.fortran_source is None:
        print_instructions()
        return 0

    if not args.fortran_source.exists():
        print(f"ERROR: Fortran source file not found: {args.fortran_source}")
        print(f"Download from: {T96_SOURCE_URL}")
        return 1

    print(f"Parsing T96 coefficients from: {args.fortran_source}")
    try:
        coeffs = parse_fortran_data_statements(args.fortran_source)
        save_params(coeffs, args.output)
        print("Done.")
        return 0
    except NotImplementedError as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
