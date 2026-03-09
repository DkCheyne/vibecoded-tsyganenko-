"""
src/igrf/loader.py
==================
Compatibility shim — re-exports from canonical coefficients module.

The CANONICAL loader/parser lives in coefficients.py.
"""

from .coefficients import *  # noqa: F401, F403
