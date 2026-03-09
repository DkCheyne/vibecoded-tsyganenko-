# Verification Report — Dipole Tilt Angle (`src/coords/dipole_tilt.py`)

## 1. Module Under Test

**File paths**
- `src/coords/dipole_tilt.py`

**Version / revision**
- Repository state as of the current test run (see `git rev-parse HEAD` in your environment).

**What it computes**
- `dipole_tilt(dt: datetime) -> float`: returns the GSM dipole tilt angle **ψ** in **radians**.
- Sign convention enforced by tests: **ψ > 0 near June solstice** and **ψ < 0 near December solstice**.

This module is used as an input to Tsyganenko-class external field models, which require dipole tilt as a driving parameter (see [Tsyganenko Models Theory](../theory/tsyganenko_models.md)).

## 2. Reference Data

**Authoritative physical reference**
- Solar declination sign and seasonal behavior are standard astronomical facts: Sun declination is positive in northern summer (around June solstice) and negative in northern winter (around December solstice).

**GSM / dipole tilt convention reference**
- The repository’s GSM sign convention is documented in:
  - [Field Line Tracing Theory](../theory/field_line_tracing.md) (GSM axes definition and right-handed triad)
  - [Project Specification](../../project_spec.md) (GSM as primary frame and dipole tilt as required input)

**Note on numeric reference values**
- This verification does **not** claim arcminute-level accuracy of ψ; it verifies **sign** and **reasonable magnitude** behavior consistent with seasonal solar declination. Full GEOPACK-accurate ψ requires UT-dependent coordinate transforms and IGRF dipole axis, which are outside this module’s scope.

## 3. Test Methodology

The following pytest functions directly exercise the module under test:

- `tests/test_coords.py::test_tilt_positive_at_june_solstice`  
  **Correctness claim:** ψ is positive near June solstice (GSM convention).  
  **Pass/Fail:** pass if `dipole_tilt(2024-06-21T12:00Z) > 0`.

- `tests/test_coords.py::test_tilt_negative_at_december_solstice`  
  **Correctness claim:** ψ is negative near December solstice.  
  **Pass/Fail:** pass if `dipole_tilt(2024-12-21T12:00Z) < 0`.

- `tests/test_coords.py::test_tilt_opposite_signs_solstices`  
  **Correctness claim:** ψ changes sign between solstices.  
  **Pass/Fail:** pass if `psi_june * psi_dec < 0`.

### Test Plan (requirement → test mapping)

| Requirement ID | Requirement statement | Test function(s) |
|---|---|---|
| R1 | Return ψ in radians with GSM seasonal sign convention (June positive, Dec negative) | `test_tilt_positive_at_june_solstice`, `test_tilt_negative_at_december_solstice` |
| R2 | ψ must change sign between opposite seasons | `test_tilt_opposite_signs_solstices` |

## 4. Results

Run `pytest -v` to populate the table below with actual values from your environment.

**Result table format**

| Case | Input datetime (UTC) | Expected sign | Actual ψ (rad) | Actual ψ (deg) | Pass? |
|---:|---|---:|---:|---:|---|
| 1 | 2024-06-21 12:00:00Z | + | (from test run) | (from test run) | yes/no |
| 2 | 2024-12-21 12:00:00Z | − | (from test run) | (from test run) | yes/no |

**Error metrics**
- For this module, verification is sign-based; absolute/relative error vs a high-precision ephemeris is not asserted.

## 5. Pass/Fail Summary

**Tolerances used**
- No numeric tolerance; sign-only assertions.

**Overall verdict**
- PASS if all three tests listed in Section 3 pass.

## 6. Validation Command

```bash
.venv/bin/python -m pytest tests/ -v
```

## 7. Known Limitations

- This is an **approximation** based on a simple solar declination formula; it is not a full GEOPACK implementation.
- Does not incorporate:
  - true geomagnetic dipole axis (IGRF-based),
  - UT-dependent GSM rotation matrices,
  - equation-of-time / orbital eccentricity corrections beyond the simple declination approximation.
- Only verifies seasonal sign behavior, not high-precision ψ values.

## Related Documents

- [Field Line Tracing Theory](../theory/field_line_tracing.md)
- [Tsyganenko Models Theory](../theory/tsyganenko_models.md)
- [Project Specification](../../project_spec.md)
