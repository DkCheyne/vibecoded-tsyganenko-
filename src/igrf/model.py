"""
src/igrf/model.py
=================
Compatibility shim — re-exports from canonical modules.

The CANONICAL implementations live in igrf.py and coefficients.py.
"""

from .igrf import *  # noqa: F401, F403
from .coefficients import *  # noqa: F401, F403
