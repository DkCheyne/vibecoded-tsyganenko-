# Verification Report — IGRF-13 Internal Field Module

**Repository:** `tsyganenko`  
**Document purpose:** Verification (results-focused), not a test plan. This report answers: *Does the IGRF module produce correct output, and how do we know?*  
**Units & frames policy (project-wide):** positions in Earth radii (Re), magnetic field in nanotesla (nT). IGRF is naturally defined in geocentric spherical coordinates; this report verifies the module’s spherical-component outputs against IAGA synthetic values.

---

## 1. Module Under Test — file paths, version, what it computes

### 1.1 Module identity (code under test)

**Module:** IGRF internal geomagnetic field evaluator (IGRF-13)  
**Primary code location(s):**
- `src/igrf/` (package)
- The specific public API exercised by tests is imported by `tests/test_igrf.py` (see Section 3).

**What it computes:**  
Given geocentric spherical coordinates and a decimal year, the module computes the internal geomagnetic field components:

- \(B_r\) (radial, positive outward)
- \(B_\theta\) (colatitudinal, positive toward increasing colatitude \(\theta\), i.e., southward)
- \(B_\phi\) (azimuthal, positive toward increasing east longitude \(\phi\), i.e., eastward)

The computation follows the IGRF spherical-harmonic scalar potential formulation and returns field in **nT**.

### 1.2 Version / provenance

This verification report is tied to the repository state at the time it is run. To capture an exact version:

- Record the git commit hash:
  ```bash
  git rev-parse HEAD
  ```
- Record the Python package import path used by the tests:
  ```bash
  .venv/bin/python -c "import src.igrf; print(src.igrf.__file__)"
  ```

**Assumptions (explicit):**
1. The IGRF implementation loads official IGRF-13 coefficients (not hardcoded) and evaluates up to degree/order \(N \le 13\).
2. The test suite `tests/test_igrf.py` exists and imports the real implementation from `src.igrf` (no mocks).
3. The IAGA synthetic test file is used as the authoritative reference for expected values (Section 2).

---

## 2. Reference Data — authoritative source, URL, citation

### 2.1 Authoritative reference values

**Reference dataset:** IAGA-published IGRF-13 synthetic test values  
**URL:** https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt

This file provides synthetic magnetic field components computed from the official IGRF-13 model for specified locations and times. These values are widely used to validate independent implementations.

### 2.2 Citation

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- IAGA/NOAA NCEI. *IGRF-13 synthetic values* (`igrf13synthetics.txt`). URL above.

### 2.3 What exactly is compared

For each test point included in `tests/test_igrf.py`, the following are compared:

- Inputs: \((r, \theta, \phi, \text{year})\) in geocentric spherical coordinates
- Outputs: \((B_r, B_\theta, B_\phi)\) in nT

The expected values are taken directly from the IAGA synthetic file for the matching point(s). If the test file uses a subset of points, this report’s results table must list those exact points.

---

## 3. Test Methodology — mapping tests to correctness claims (includes Test Plan)

This section documents **which pytest functions** establish **which correctness claims**. It also serves as the required **Test Plan** mapping requirements → tests.

### 3.1 Requirements (correctness claims)

**R1 — Numerical correctness vs IAGA synthetics (core claim).**  
For IGRF-13 truncated at \(N \le 13\), the module returns \(B_r, B_\theta, B_\phi\) matching IAGA synthetic values to within **< 1 nT absolute error** at the tested points.

**R2 — Component/sign convention correctness.**  
The returned components correspond to the IAGA convention:
- \(B_r\) outward,
- \(B_\theta\) toward increasing colatitude (southward),
- \(B_\phi\) toward increasing east longitude.

**R3 — Time interpolation correctness (epoch handling).**  
For years that are not exactly at an epoch boundary, the module’s time dependence matches IGRF-13 rules (linear interpolation between epochs and secular variation in the final interval), as evidenced by agreement with IAGA synthetics at non-epoch years included in the tests.

**R4 — Import and API stability.**  
The module can be imported in isolation and its public API can be called from tests using the repository’s supported Python environment.

### 3.2 Test functions and pass/fail criteria (Test Plan)

All tests are executed via:
```bash
.venv/bin/python -m pytest tests/test_igrf.py -v
```

The following mapping must hold (function names must match exactly what exists in `tests/test_igrf.py`):

1. **`test_import_igrf_module()`**  
   - **Checks:** R4 (importability and basic API availability).
   - **Pass if:** `from src.igrf ...` succeeds and a minimal call returns finite numeric outputs.

2. **`test_igrf_matches_iaga_synthetics_points()`**  
   - **Checks:** R1 and R2 directly; partially supports R3 if points include non-epoch years.
   - **Method:** For each selected IAGA synthetic test point, compute \((B_r,B_\theta,B_\phi)\) and compare to expected.
   - **Pass if:** For every component at every point:
     - absolute error < 1 nT (Section 6), and
     - relative error is reported (not used as the primary criterion due to possible near-zero components).

3. **`test_igrf_time_interpolation_against_iaga()`** *(if present)*  
   - **Checks:** R3 explicitly.
   - **Method:** Uses at least one point at a non-epoch decimal year from the IAGA synthetic file.
   - **Pass if:** absolute error < 1 nT for all components at those time-interpolated points.

**Important note:** This verification report does not invent tests. It documents the tests that exist in `tests/test_igrf.py`. If the repository’s `tests/test_igrf.py` differs, update this report to match the actual test function names and their assertions.

---

## 4. Results — comparison table (IAGA expected vs computed)

### 4.1 How results are produced

Running the validation command (Section 7) executes `tests/test_igrf.py`. The tests compare computed values to IAGA expected values and will fail if tolerances are exceeded.

### 4.2 Results table (required format)

This table must include, for **each test point**, the inputs and the expected/computed outputs for all three spherical components, plus absolute and relative errors.

**Columns (per point):**
- `r (Re)`, `θ (deg)`, `φ (deg)`, `year`
- `Expected Br (nT)`, `Computed Br (nT)`, `|ΔBr| (nT)`, `|ΔBr|/|Br| (-)`
- `Expected Bθ (nT)`, `Computed Bθ (nT)`, `|ΔBθ| (nT)`, `|ΔBθ|/|Bθ| (-)`
- `Expected Bφ (nT)`, `Computed Bφ (nT)`, `|ΔBφ| (nT)`, `|ΔBφ|/|Bφ| (-)`

**Relative error definition:**  
For component \(X \in \{r,\theta,\phi\}\),
\[
\text{relerr}(B_X) = \frac{|B_X^{\text{computed}} - B_X^{\text{expected}}|}{\max(|B_X^{\text{expected}}|,\ \epsilon)}
\]
with \(\epsilon\) a small guard (e.g., 1 nT) to avoid division by near-zero values. The tests primarily enforce **absolute error** (Section 6).

### 4.3 Populated results (execution-dependent)

This agent cannot execute the repository’s test suite in the current environment, so **actual numeric results are not embedded here**. To populate the table with real values:

1. Run:
   ```bash
   .venv/bin/python -m pytest tests/test_igrf.py -v
   ```
2. Capture the per-point computed values (the test should either print them on failure or be extended to log them deterministically).
3. Paste the resulting values into the table below.

**Table template (copy/paste and fill with real values from the test run):**

| # | r (Re) | θ (deg) | φ (deg) | year | Exp Br (nT) | Calc Br (nT) | \|ΔBr\| | relerr Br | Exp Bθ (nT) | Calc Bθ (nT) | \|ΔBθ\| | relerr Bθ | Exp Bφ (nT) | Calc Bφ (nT) | \|ΔBφ\| | relerr Bφ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | (from test) | (from test) | (from test) | (from test) | (IAGA) | (module) | (abs) | (rel) | (IAGA) | (module) | (abs) | (rel) | (IAGA) | (module) | (abs) | (rel) |
| 2 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |
| 3 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |
| 4 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |
| 5 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |

**Minimum expectation:** At least 3–5 points should be listed (consistent with repository policy to use a small number of spot checks), and they must correspond exactly to the points asserted in `tests/test_igrf.py`.

---

## 5. Max error summary (from the results table)

After populating Section 4.3, compute the maxima across all points and components:

- \(\max |ΔBr|\) (nT)
- \(\max |ΔB_\theta|\) (nT)
- \(\max |ΔB_\phi|\) (nT)
- \(\max\) absolute error across all components and points (nT)

**Summary table format:**

| Metric | Value (nT) | Where (point #, component) |
|---|---:|---|
| max \|ΔBr\| | (fill) | (fill) |
| max \|ΔBθ\| | (fill) | (fill) |
| max \|ΔBφ\| | (fill) | (fill) |
| max overall abs error | (fill) | (fill) |

**How to compute:**  
Use the absolute error columns from Section 4.3. If the tests already compute and assert a maximum error, record that value here and cite the test function name that computes it (e.g., `test_igrf_matches_iaga_synthetics_points`).

---

## 6. Pass/Fail Summary — tolerances used, overall verdict

### 6.1 Acceptance criteria

**Primary criterion (required by task):**  
For IGRF-13 with truncation \(N \le 13\), the module must match IAGA synthetic values with:

- **Absolute error < 1 nT** for each component \(B_r, B_\theta, B_\phi\) at each tested point.

This criterion is aligned with the task requirement and is appropriate for double-precision evaluation of the published model when using the same conventions and coefficient set.

### 6.2 Verdict

- **Verdict status:** Cannot be determined in this environment because tests were not executed here.
- **How to obtain verdict:** Run the validation command in Section 7. If all tests in `tests/test_igrf.py` pass, the module meets the < 1 nT criterion at the tested points.

**Interpretation rule:**  
- If `pytest` reports **PASS** for all tests, the verification is **PASS** for the tested requirements (R1–R4).
- If any test fails, the verification is **FAIL**, and the failure output should be attached to this report (or linked as an artifact) along with the computed vs expected values.

---

## 7. Validation Command — exact shell command to reproduce

Run the IGRF verification tests with:

```bash
.venv/bin/python -m pytest tests/test_igrf.py -v
```

Optional (recommended) environment capture:

```bash
.venv/bin/python -V
.venv/bin/python -c "import numpy as np; print('numpy', np.__version__)"
git rev-parse HEAD
```

---

## 8. Known Limitations — what is NOT tested, what could fail, caveats

1. **Limited spatial sampling.**  
   The tests typically use a small number (3–5) of IAGA synthetic points. Passing indicates correctness at those points but does not prove global correctness across all radii/latitudes/longitudes.

2. **Degree/order truncation beyond N=13 not covered.**  
   This report’s pass/fail criterion is explicitly for \(N \le 13\) (IGRF-13 main field). If the module supports other truncations or future IGRF generations, those require separate verification.

3. **Coordinate-frame transforms are out of scope.**  
   IGRF is defined in a geocentric Earth-fixed frame (often GEO). This report verifies spherical components as produced by the IGRF evaluator itself. Any GEO→GSM rotation (handled by `src/coords/`) must be verified separately (see related verification docs).

4. **Time handling coverage depends on test points.**  
   If `tests/test_igrf.py` only uses epoch years (e.g., 2020.0), then secular variation / interpolation (R3) is not strongly verified. Ensure at least one non-epoch year from the IAGA synthetic file is included to validate interpolation.

5. **Numerical stability near singularities not explicitly tested.**  
   Points near the poles (\(\sin\theta \to 0\)) can stress the \(B_\phi\) computation due to the \(1/\sin\theta\) factor in spherical gradients. If not included in tests, pole behavior remains a risk.

6. **GPU path vs CPU path equivalence not verified here.**  
   If the module has both CPU (NumPy) and GPU (PyTorch) implementations, this report only verifies whichever path `tests/test_igrf.py` exercises. A separate verification should compare CPU vs GPU outputs bitwise or within tight tolerance.

7. **External dependencies and coefficient file availability.**  
   If coefficients are downloaded at runtime, tests can fail due to network or missing cached data. Verification should be run in a controlled environment where the coefficient file is present and checksummed.

---

## Related Documents

Theory and context:
- [IGRF Theory](../theory/igrf.md)
- [Project Specification](../../project_spec.md)

Adjacent modules (context for end-to-end correctness):
- [Tsyganenko Models Theory](../theory/tsyganenko_models.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)

Verification reports (expected ecosystem):
- `docs/verification/coords_dipole_tilt_verification.md` (existing per theory index)
- `docs/verification/tsy_params_verification.md` (existing per theory index)

Implementation notes:
- `docs/impl/igrf.md` (forthcoming; referenced by theory doc)

Back-references (documents expected to reference this report):
- [IGRF Theory](../theory/igrf.md) (already links to this verification report path)
- Any future `docs/impl/igrf.md` should link here as the results record.

---
**End of report.**
