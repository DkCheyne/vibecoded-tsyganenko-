# Verification Report — IGRF Module (IGRF-13 internal field + solar-wind helper)

**Repository:** `tsyganenko`  
**Verification scope:** Python unit tests in `tests/test_igrf.py` executed under pytest  
**Coordinate/unit policy:** This repository’s simulation uses **GSM** positions in Earth radii ($R_E$) and magnetic field in **nT** (see theory). The IGRF model itself is defined in an Earth-fixed geocentric frame (commonly GEO) and is typically rotated into GSM by the coordinate transform layer; this verification report focuses on the IGRF module’s loader/import surface and the solar-wind dynamic pressure helper that is exercised by the current test suite.

---

## 1. Module Under Test

### 1.1 File paths and what they compute

The test suite `tests/test_igrf.py` exercises the public import surface of the IGRF package and a solar-wind helper used by Tsyganenko parameterization:

- **IGRF package (internal field model)**
  - Path: `src/igrf/` (package)
  - What it computes (intended): IGRF Gauss coefficient loading/interpolation and internal magnetic field evaluation (spherical harmonic expansion) for use as $\mathbf{B}_\mathrm{IGRF}$ in the total field.
  - What is actually verified by the provided test output: module importability and presence of expected public names; coefficient loader tests are collected but skipped in this run (see Results).

- **Solar wind dynamic pressure helper**
  - Path: within the IGRF-related module namespace imported by `tests/test_igrf.py` (exact function name inferred from test names: `derive_pdyn`)
  - What it computes: solar wind dynamic pressure $P_\mathrm{dyn}$ in **nPa** from number density and bulk speed (typical Tsyganenko input parameter).
  - What is verified by the provided test output: API accepts keyword and positional arguments; formula behavior and typical-value behavior are asserted (tests pass, but the pytest output does not include numeric printouts).

### 1.2 Version / revision under test

The pytest output does not include a git commit hash or package version string. Therefore, this report identifies the revision by repository root and test execution context:

- `rootdir: /home/dkche/code/Special_Projects/tsyganenko`
- Python: **3.12.3**
- pytest: **9.0.2**
- pluggy: **1.6.0**

**Assumptions (explicit):**
1. The module under test is the code currently present in the working tree at the `rootdir` shown above.
2. No local, uncommitted modifications are distinguished in the pytest output; this report cannot assert a specific commit SHA.

---

## 2. Reference Data

### 2.1 Authoritative IGRF sources (coefficients and synthetic test values)

The authoritative sources for IGRF-13 coefficients and published synthetic validation values are:

1. **IAGA/NOAA IGRF-13 coefficient file**  
   URL: https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt  
   Publisher: NOAA NCEI / IAGA V-MOD  
   Use in verification: authoritative Gauss coefficients $g_n^m$, $h_n^m$ and secular variation terms used by loaders/interpolators.

2. **IAGA IGRF-13 synthetic test values**  
   URL: https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt  
   Publisher: NOAA NCEI / IAGA V-MOD  
   Use in verification: published reference field components at specified locations/times for spot-checking an implementation.

3. **Primary citation for IGRF-13**  
   Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.  
   DOI (journal landing): https://doi.org/10.1186/s40623-020-01288-x

### 2.2 Reference for dynamic pressure usage in Tsyganenko-class models

Dynamic pressure is a standard Tsyganenko input parameter (nPa). The repository-level context for parameter usage is described in:

- [`project_spec.md`](../../project_spec.md) (solar wind parameters section; $P_\mathrm{dyn}$ in nPa)

**Note:** The current pytest output does not show any numeric comparisons against IAGA synthetic field values; coefficient-based tests are skipped in this run, so the authoritative IAGA numeric tables are not yet exercised by the executed tests.

---

## 3. Test Methodology (Executed Tests → Correctness Claims)

This section maps each collected test function to a specific correctness claim. The mapping is based on the test names shown in the pytest output.

### 3.1 Imports and public API surface

- `tests/test_igrf.py::TestCoefficientsLoader::test_imports`  
  **Claim:** The coefficient loader module(s) required for IGRF operation can be imported in the test environment.  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestCoefficientsLoader::test_igrf_coefficients_is_dataclass`  
  **Claim:** The coefficients container type is a Python `dataclass`, ensuring predictable field structure and immutability/clarity expectations.  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestIGRFImports::test_igrf_module_imports`  
  **Claim:** The top-level IGRF module/package imports successfully (no ImportError, missing optional deps, or syntax errors).  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestIGRFImports::test_igrf_module_has_expected_names`  
  **Claim:** The IGRF module exposes the expected public names (functions/classes/constants) required by downstream code.  
  **Pass criterion:** Test status is PASSED.

### 3.2 Solar wind dynamic pressure helper (`derive_pdyn`)

- `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_keyword_args`  
  **Claim:** `derive_pdyn` accepts keyword arguments as intended (API stability).  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_positional_args`  
  **Claim:** `derive_pdyn` accepts positional arguments as intended (API stability).  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_formula`  
  **Claim:** `derive_pdyn` implements the expected formula for $P_\mathrm{dyn}$ (units: nPa) consistent with repository conventions.  
  **Pass criterion:** Test status is PASSED.

- `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_typical_values`  
  **Claim:** For typical solar wind values, `derive_pdyn` returns a plausible dynamic pressure consistent with the formula and expected magnitude.  
  **Pass criterion:** Test status is PASSED.

### 3.3 Coefficient loader and interpolation (collected but skipped)

The following tests were collected but **SKIPPED** in the provided run; therefore, no executed evidence is available here for the corresponding claims:

- `tests/test_igrf.py::TestCoefficientsLoader::test_load_igrf13_returns_igrf_coefficients`
- `tests/test_igrf.py::TestCoefficientsLoader::test_n_max`
- `tests/test_igrf.py::TestCoefficientsLoader::test_epochs_shape_and_values`
- `tests/test_igrf.py::TestCoefficientsLoader::test_g_h_shapes`
- `tests/test_igrf.py::TestCoefficientsLoader::test_g_sv_h_sv_shapes`
- `tests/test_igrf.py::TestCoefficientsLoader::test_spot_check_2020_epoch`
- `tests/test_igrf.py::TestCoefficientsLoader::test_interpolate_coefficients`
- `tests/test_igrf.py::TestCoefficientsLoader::test_load_igrf13_explicit_path`

The skip reason is truncated in the pytest output for at least one test (`SKIPPED (IGRF...)`), so this report cannot state the exact condition (e.g., missing data file, missing environment variable, or network-disabled download step) beyond “IGRF…” appearing in the skip message.

---

## Test Plan (Mandatory; requirements → tests)

This section enumerates every collected test function and states what constitutes pass/fail. It is a plan in the sense of traceability, but the **Results** section documents what happened in the provided run.

### Requirement R1 — IGRF module importability and stable public API
- `test_imports`: PASS if imports succeed; FAIL if ImportError/SyntaxError occurs.
- `test_igrf_module_imports`: PASS if `src.igrf` top-level import succeeds; FAIL otherwise.
- `test_igrf_module_has_expected_names`: PASS if required names exist; FAIL if missing/renamed.

### Requirement R2 — Coefficient container structure is explicit and stable
- `test_igrf_coefficients_is_dataclass`: PASS if coefficients type is a `dataclass`; FAIL otherwise.

### Requirement R3 — Coefficient file loading returns a structured coefficient object (IGRF-13)
- `test_load_igrf13_returns_igrf_coefficients`: PASS if loader returns the expected dataclass instance; FAIL otherwise.  
  Status in this run: SKIPPED.

### Requirement R4 — Maximum degree/order and array shapes match IGRF-13 specification
- `test_n_max`: PASS if maximum degree/order matches expected; FAIL otherwise.  
  Status in this run: SKIPPED.
- `test_epochs_shape_and_values`: PASS if epoch list/array matches expected structure and values; FAIL otherwise.  
  Status in this run: SKIPPED.
- `test_g_h_shapes`: PASS if main-field coefficient arrays have correct shapes; FAIL otherwise.  
  Status in this run: SKIPPED.
- `test_g_sv_h_sv_shapes`: PASS if secular-variation arrays have correct shapes; FAIL otherwise.  
  Status in this run: SKIPPED.

### Requirement R5 — Spot-check coefficient values at a known epoch match IAGA/NOAA file
- `test_spot_check_2020_epoch`: PASS if selected coefficients match reference; FAIL otherwise.  
  Status in this run: SKIPPED.

### Requirement R6 — Time interpolation of coefficients is correct
- `test_interpolate_coefficients`: PASS if interpolation matches expected behavior; FAIL otherwise.  
  Status in this run: SKIPPED.

### Requirement R7 — Loader supports explicit coefficient file path
- `test_load_igrf13_explicit_path`: PASS if explicit path load works; FAIL otherwise.  
  Status in this run: SKIPPED.

### Requirement R8 — Solar wind dynamic pressure helper is correct and stable
- `test_derive_pdyn_keyword_args`: PASS if keyword-arg call works and matches expected; FAIL otherwise.
- `test_derive_pdyn_positional_args`: PASS if positional-arg call works and matches expected; FAIL otherwise.
- `test_derive_pdyn_formula`: PASS if formula matches expected; FAIL otherwise.
- `test_derive_pdyn_typical_values`: PASS if typical values produce expected magnitude/value; FAIL otherwise.

---

## 4. Results (Using the Provided pytest Output)

### 4.1 Parsed test statuses

The following table is derived strictly from the provided `pytest -v` output. The output does not include printed numeric values or assertion diffs for PASSED tests, so numeric columns are reported as “N/A” and the “Actual output” column records the status text required by this verification template.

| Test (pytest nodeid) | Status | Expected output (reference) | Actual output (from pytest) | Absolute error | Relative error |
|---|---|---|---|---:|---:|
| `tests/test_igrf.py::TestCoefficientsLoader::test_imports` | PASSED | Import succeeds | PASSED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_igrf_coefficients_is_dataclass` | PASSED | Dataclass type | PASSED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_load_igrf13_returns_igrf_coefficients` | SKIPPED | Coeff loader returns coefficients object | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_n_max` | SKIPPED (IGRF...) | `n_max` matches IGRF-13 | SKIPPED (IGRF...) | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_epochs_shape_and_values` | SKIPPED | Epoch array matches IAGA file | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_g_h_shapes` | SKIPPED | `g/h` shapes correct | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_g_sv_h_sv_shapes` | SKIPPED | `g_sv/h_sv` shapes correct | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_spot_check_2020_epoch` | SKIPPED | Selected 2020.0 coefficients match IAGA | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_interpolate_coefficients` | SKIPPED | Interpolation matches spec | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestCoefficientsLoader::test_load_igrf13_explicit_path` | SKIPPED | Explicit path load works | SKIPPED | N/A | N/A |
| `tests/test_igrf.py::TestIGRFImports::test_igrf_module_imports` | PASSED | Import succeeds | PASSED | N/A | N/A |
| `tests/test_igrf.py::TestIGRFImports::test_igrf_module_has_expected_names` | PASSED | Names present | PASSED | N/A | N/A |
| `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_keyword_args` | PASSED | API accepts kwargs | PASSED (no numeric output captured) | N/A | N/A |
| `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_positional_args` | PASSED | API accepts positional args | PASSED (no numeric output captured) | N/A | N/A |
| `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_formula` | PASSED | Formula correct | PASSED (no numeric output captured) | N/A | N/A |
| `tests/test_igrf.py::TestSolarWindParams::test_derive_pdyn_typical_values` | PASSED | Typical values correct | PASSED (no numeric output captured) | N/A | N/A |

### 4.2 Warnings observed during the run

The pytest run emitted one warning:

- `PytestConfigWarning: Unknown config option: asyncio_mode`  
  Location shown in output: `.venv/lib/python3.12/site-packages/_pytest/config/__init__.py:1428`

This warning does not indicate a numerical correctness issue in IGRF; it indicates a pytest configuration option not recognized by the installed pytest/plugins set.

---

## 5. Pass/Fail Summary

Counts taken from the provided pytest output:

- **Passed:** 8  
- **Failed:** 0  
- **Skipped:** 8  
- **Warnings:** 1

**Exact pytest summary line:**

`=================== 8 passed, 8 skipped, 1 warning in 0.14s ===================`

---

## 6. Validation Command (Reproducibility)

Run the IGRF test suite exactly as required by repository policy:

```sh
.venv/bin/python -m pytest -v tests/test_igrf.py
```

---

## 7. Known Limitations (What is not yet verified by the executed run)

1. **No executed numeric validation against IAGA synthetic field values.**  
   Although the repository cites the IAGA synthetic dataset (`igrf13synthetics.txt`) as the authoritative reference for field outputs, the provided pytest run shows that coefficient loader and spot-check tests are **skipped**, and the executed tests do not print or report numeric field component comparisons.

2. **Coefficient loading/interpolation behavior is not evidenced in this run.**  
   Eight loader/interpolation tests were collected but skipped, including:
   - epoch structure checks,
   - coefficient array shape checks,
   - a 2020 epoch spot-check,
   - interpolation checks,
   - explicit-path loading.
   Until these tests execute, this report cannot claim that the module reproduces IAGA coefficient values or interpolation rules.

3. **GPU path is not verified here.**  
   The repository’s project goal includes GPU acceleration (PyTorch/ROCm). The provided test output does not indicate any GPU execution, device selection, or CPU/GPU parity checks for IGRF evaluation.

4. **Coordinate transforms (GEO↔GSM) are out of scope for this report.**  
   IGRF is defined in GEO; the simulation uses GSM. Correctness of rotations belongs to the coordinate transform module and its verification report(s), not to this IGRF-only test output.

---

## Related Documents

- Theory basis for IGRF evaluation: [IGRF Theory](../theory/igrf.md)
- High-level system and parameter conventions: [`project_spec.md`](../../project_spec.md)
- External field context (why IGRF is summed with Tsyganenko models): [Tsyganenko Models Theory](../theory/tsyganenko_models.md)
- Field-line usage context (consumes total field): [Field Line Tracing Theory](../theory/field_line_tracing.md)
- Implementation notes: [IGRF Implementation](../impl/igrf.md) (forthcoming)
- This verification report (referenced by theory doc): [IGRF Verification](./igrf_verification.md)
