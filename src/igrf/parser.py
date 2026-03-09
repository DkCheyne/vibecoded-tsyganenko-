"""
src/igrf/parser.py
==================
Compatibility shim — re-exports from canonical coefficients module.

The CANONICAL parser lives in coefficients.py.
"""

from .coefficients import *  # noqa: F401, F403
