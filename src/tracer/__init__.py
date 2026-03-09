"""
GPU field-line tracer package.
"""
from .tracer import (
    TracerConfig,
    TraceResult,
    trace_field_line,
    trace_field_lines,
    make_dipole_seeds,
    make_equatorial_seeds,
)
