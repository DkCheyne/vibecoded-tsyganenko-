"""
src/igrf/__init__.py
====================
Public API for the IGRF module.

Canonical modules:
  - igrf.py        : field evaluation
  - coefficients.py: coefficient parser
  - legendre.py    : Schmidt quasi-normalized Legendre functions

Compatibility shims (core.py, model.py, parser.py, loader.py) re-export
from the canonical modules.
"""

# Re-export everything from the canonical modules.
# Using wildcard imports so we don't hardcode specific symbol names —
# the canonical modules define their own __all__ or public API.
from .legendre import *  # noqa: F401, F403
from .coefficients import *  # noqa: F401, F403
from .igrf import *  # noqa: F401, F403
