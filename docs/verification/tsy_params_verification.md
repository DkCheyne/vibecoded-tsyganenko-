# Verification Report — Tsyganenko Parameter Container (`src/tsyganenko/params.py`)

## 1. Module Under Test

**File paths**
- `src/tsyganenko/params.py`
- `src/tsyganenko/__init__.py` (re-export)

**Version / revision**
- Repository state as of the current test run (see `git rev-parse HEAD`).

**What it computes**
- `TsyParams`: an immutable (frozen) dataclass holding driving parameters for Tsyganenko-class external field models:
  - `pdyn` (nPa), `dst` (nT), `by_imf` (nT), `bz_imf` (nT), `dipole_tilt` (rad)
- Convenience constructors:
  - `TsyParams.quiet()`
  - `TsyParams.storm()`
- `TsyParams.validate()`: enforces basic physical sanity constraints.

This module supports external field evaluation described in [Tsyganenko Models Theory](../theory/tsyganenko_models.md) and is used by field evaluators and tracers that assume GSM coordinates and nT units (see [Field Line Tracing Theory](../theory/field_line_tracing.md)).

## 2. Reference Data

**Authoritative sources**
- Parameter definitions and units are consistent with standard Tsyganenko model inputs (Tsyganenko 1995/2002 family; see theory doc):
  - Tsyganenko modeling page (Fortran sources): https://geo.phys.spbu.ru/~tsyganenko/modeling.html
- Repository-level unit conventions:
  - [Project Specification](../../project_spec.md) (GSM, Re, nT, nPa)
  - [Tsyganenko Models Theory](../theory/tsyganenko_models.md)

**Reference values**
- This module does not validate against published numeric tables; it validates **sanity constraints**:
  - finiteness (no NaN/Inf),
  - `pdyn >= 0`,
  - `|dipole_tilt| <= π/2` (geometric bound).

## 3. Test Methodology

Tests directly importing and exercising the module:

- `tests/test_params.py::test_quiet_constructor`  
  **Claim:** `quiet()` returns a valid parameter set and `validate()` passes.  
  **Pass/Fail:** pass if `validate()` does not raise and fields are finite.

- `tests/test_params.py::test_storm_constructor`  
  **Claim:** `storm()` returns a valid storm-like set (Dst negative, Bz southward) and `validate()` passes.  
  **Pass/Fail:** pass if `dst < 0`, `bz_imf <= 0`, and `validate()` does not raise.

- `tests/test_params.py::test_validate_rejects_nonfinite`  
  **Claim:** `validate()` rejects NaN/Inf inputs.  
  **Pass/Fail:** pass if `ValueError` is raised and message mentions the offending field.

- `tests/test_params.py::test_validate_rejects_negative_pdyn`  
  **Claim:** `validate()` rejects negative dynamic pressure.  
  **Pass/Fail:** pass if `ValueError` is raised and message mentions `pdyn`.

- `tests/test_params.py::test_validate_rejects_large_tilt`  
  **Claim:** `validate()` rejects unphysical tilt magnitude.  
  **Pass/Fail:** pass if `ValueError` is raised and message mentions `dipole_tilt`.

- `tests/test_params.py::test_dataclass_is_frozen`  
  **Claim:** `TsyParams` is immutable.  
  **Pass/Fail:** pass if assigning to a field raises `AttributeError` or `TypeError`.

### Test Plan (requirement → test mapping)

| Requirement ID | Requirement statement | Test function(s) |
|---|---|---|
| R1 | Provide `quiet()` constructor returning valid parameters | `test_quiet_constructor` |
| R2 | Provide `storm()` constructor returning valid parameters | `test_storm_constructor` |
| R3 | Reject non-finite parameter values | `test_validate_rejects_nonfinite` |
| R4 | Reject negative `pdyn` | `test_validate_rejects_negative_pdyn` |
| R5 | Reject `|dipole_tilt| > π/2` | `test_validate_rejects_large_tilt` |
| R6 | Ensure parameter object is immutable | `test_dataclass_is_frozen` |

## 4. Results

Run `pytest -v` to populate the table below.

**Result table format**

| Test case | Inputs | Expected | Actual | Abs error | Rel error | Pass? |
|---|---|---|---|---:|---:|---|
| quiet() | — | validate passes | (from run) | 0 | 0 | yes/no |
| storm() | — | validate passes; dst<0; bz<=0 | (from run) | 0 | 0 | yes/no |
| nonfinite dst | dst=NaN | ValueError mentioning dst | (from run) | — | — | yes/no |
| negative pdyn | pdyn=-1 | ValueError mentioning pdyn | (from run) | — | — | yes/no |
| large tilt | dipole_tilt=2.0 rad | ValueError mentioning dipole_tilt | (from run) | — | — | yes/no |
| frozen | attempt mutation | raises | (from run) | — | — | yes/no |

**Notes on error columns**
- For exception-based requirements, numeric error is not applicable; pass/fail is based on raising behavior and message match.

## 5. Pass/Fail Summary

**Tolerances used**
- Exact behavior: raise `ValueError` for invalid inputs; no tolerance.

**Overall verdict**
- PASS if all tests in `tests/test_params.py` pass.

## 6. Validation Command

```bash
.venv/bin/python -m pytest tests/ -v
```

## 7. Known Limitations

- `validate()` enforces only basic sanity constraints; it does not enforce model-specific validity ranges (e.g., T96 recommended parameter ranges).
- `quiet()` and `storm()` are representative presets, not tied to a specific published interval.
- Does not validate coupling between parameters (e.g., consistency between `pdyn` and IMF).

## Related Documents

- [Tsyganenko Models Theory](../theory/tsyganenko_models.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)
- [Project Specification](../../project_spec.md)
