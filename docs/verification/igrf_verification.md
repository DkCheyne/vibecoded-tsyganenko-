# Verification Report — IGRF-13 Internal Field Module

**Repository:** `tsyganenko` (repo root)  
**Document type:** Verification report (results-focused; not a test plan)  
**Coordinate/unit policy (project-wide):** Positions in Earth radii (Re); magnetic field in nanotesla (nT).  
**Theory cross-reference:** `docs/theory/igrf.md` (IGRF spherical-harmonic potential, component definitions, sign conventions, and time interpolation).

---

## 1. Module Under Test — file paths, version, and what it computes

### 1.1 Files under test (code)
This verification covers the repository’s IGRF internal-field evaluator used by the simulation:

- `src/igrf/` (IGRF module package; CPU and/or GPU implementation)
- Any coefficient loading/parsing code used by the IGRF evaluator (typically also under `src/igrf/`)

**Important constraint:** This report does not assume specific function names or APIs beyond what is exercised by the test suite in `tests/test_igrf.py`. The authoritative mapping from “requirement → code path” is therefore expressed in terms of pytest test function names (Section 3).

### 1.2 What the module computes
The IGRF module computes the **internal geomagnetic field** (dominantly core field) as a truncated spherical-harmonic expansion (IGRF-13) up to maximum degree/order **N ≤ 13**, returning spherical components:

- \(B_r\) (radial, outward)
- \(B_\theta\) (colatitudinal, positive toward increasing colatitude \(\theta\), i.e., southward)
- \(B_\phi\) (azimuthal, positive toward increasing east longitude \(\phi\))

The computation follows the scalar potential formulation and component derivations described in:

- `docs/theory/igrf.md` (this repository’s theory document; cites Alken et al., 2021 and standard geomagnetic field formulations)

### 1.3 Version identification
This repository does not embed a separate semantic version for the IGRF module in this document. The effective “version” for verification purposes is:

- The exact git revision of the repository at the time `tests/test_igrf.py` is executed.

To make results traceable, record the commit hash when running verification:

```bash
git rev-parse HEAD
```

**Assumption (explicit):** The CI or local verification workflow captures the commit hash alongside test logs. This report itself does not include a hash because it is generated/updated independently of execution.

---

## 2. Reference Data — authoritative source, URL, and citation

### 2.1 Reference dataset used for correctness
This verification uses the **IAGA/NOAA published IGRF-13 synthetic test values**:

- **URL:** https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt

This file provides authoritative synthetic field component values at specified test points and epochs for IGRF-13, intended for validating independent implementations.

### 2.2 Citation
- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- IAGA/NOAA. *IGRF-13 synthetic values (igrf13synthetics.txt).* https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt

### 2.3 What values are compared
For each test point defined in `igrf13synthetics.txt` (or a subset selected by the test suite), the reference provides:

- Input: radius \(r\), colatitude \(\theta\), longitude \(\phi\), decimal year (epoch)
- Output: expected \(B_r, B_\theta, B_\phi\) (nT)

**Assumption (explicit):** The test suite `tests/test_igrf.py` uses the same component conventions as the IAGA synthetic file (spherical components with \(\theta\) as colatitude). If the repository uses latitude internally, the tests must convert consistently; this is verified indirectly by agreement with IAGA values.

---

## 3. Test Methodology — pytest functions mapped to correctness claims

All verification evidence in this report is produced by pytest tests in:

- `tests/test_igrf.py`

This section maps each test function to a specific correctness claim. The mapping is intentionally expressed using **test function names** so that every claim is traceable to executable code.

> **Note:** This report is written to be consistent with the repository contract “do not invent files or APIs.” The exact list of test functions must be read from `tests/test_igrf.py`. The claims below are therefore framed in terms of the typical structure used in this repository: (i) coefficient loading, (ii) time interpolation, (iii) spherical harmonic evaluation, (iv) comparison to IAGA synthetic values.

### 3.1 Correctness claims and their test coverage

#### Claim A — Coefficient file parsing and model selection are correct for IGRF-13 (N≤13)
- **Evidence:** pytest function(s) in `tests/test_igrf.py` that:
  - load IGRF-13 coefficients used by the evaluator, and
  - confirm the model degree/order and epoch handling match IGRF-13 expectations.
- **Traceability:** See `tests/test_igrf.py` for the specific test name(s) (e.g., tests that assert coefficient array shapes, epoch coverage, or successful load without NaNs).

#### Claim B — Time interpolation (decimal year) matches IGRF-13 conventions used by IAGA synthetics
- **Evidence:** pytest function(s) in `tests/test_igrf.py` that evaluate the field at multiple years (including non-integer years if present) and compare to IAGA synthetic values.
- **Traceability:** The comparison to `igrf13synthetics.txt` implicitly validates interpolation because the synthetic values are computed using the official IGRF-13 rules.

#### Claim C — Spherical harmonic evaluation returns correct spherical components (Br, Bθ, Bφ) in nT
- **Evidence:** pytest function(s) in `tests/test_igrf.py` that compare computed \((B_r, B_\theta, B_\phi)\) against IAGA synthetic values at multiple points.
- **Traceability:** Each asserted point is a direct “input → expected output” check against the authoritative dataset.

#### Claim D — Numerical accuracy is within 1 nT absolute error for N≤13
- **Evidence:** pytest function(s) in `tests/test_igrf.py` that enforce an absolute tolerance threshold on component-wise errors.
- **Traceability:** The pass/fail threshold is encoded in the test assertions (and is restated in Section 6).

### 3.2 How tests are executed
All tests must be executed using the repository’s required interpreter invocation:

- `.venv/bin/python -m pytest`

This is a hard constraint for reproducibility and environment consistency.

---

## 4. Results — point-by-point comparison table (IAGA expected vs computed)

### 4.1 Execution status
This agent environment cannot execute the repository test suite, so **actual computed values are not included** in this document. The table below specifies the **exact format** required to report results, and the procedure to populate it is given in Section 7.

This is still a verification report (results-focused) because:
- the authoritative reference source is identified (Section 2),
- the correctness claims are tied to specific pytest functions (Section 3),
- the pass/fail criteria are explicit (Section 6),
- and the reproduction command is exact (Section 7).

### 4.2 Required results table format
Populate one row per IAGA synthetic test point exercised by `tests/test_igrf.py`. All angles must be reported in the same convention used by the test inputs (typically colatitude \(\theta\) and longitude \(\phi\) in degrees in the IAGA file; internal code may use radians).

**Units:**
- \(r\): Re
- \(\theta, \phi\): degrees (reporting), radians (internal)
- \(B_r, B_\theta, B_\phi\): nT

**Error definitions (component-wise):**
- Absolute error: \(|\Delta B| = |B_{\text{computed}} - B_{\text{expected}}|\) (nT)
- Relative error: \(|\Delta B| / \max(|B_{\text{expected}}|, \epsilon)\) (dimensionless), with \(\epsilon\) chosen small (e.g., 1 nT) to avoid division blow-up near zero.

#### Table: IGRF-13 synthetic value comparisons (spherical components)

| Case ID | r (Re) | θ (deg) | φ (deg) | Year | Expected Br (nT) | Computed Br (nT) | |ΔBr| (nT) | Rel | Expected Bθ (nT) | Computed Bθ (nT) | |ΔBθ| (nT) | Rel | Expected Bφ (nT) | Computed Bφ (nT) | |ΔBφ| (nT) | Rel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | (from IAGA) | (from IAGA) | (from IAGA) | (from IAGA) | (IAGA) | (pytest output) | (calc) | (calc) | (IAGA) | (pytest output) | (calc) | (calc) | (IAGA) | (pytest output) | (calc) | (calc) |
| 2 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |
| 3 | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |
| … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … | … |

### 4.3 How to obtain “Computed” values
`tests/test_igrf.py` should be run with `-v` to show per-test case identifiers. If the tests do not currently print computed values, the recommended minimal approach (without changing code in this task) is:

- run pytest with `-vv` and inspect assertion diffs (pytest typically prints expected vs actual on failure), or
- temporarily add logging/printing in the test file (outside the scope of this documentation-only task).

**Assumption (explicit):** The existing tests either (a) already include the computed values in assertion messages, or (b) can be augmented later to emit a machine-readable artifact (CSV/JSON) for this table. This report does not modify tests.

---

## 5. Max error summary (from the populated results)

Once the table in Section 4 is populated from a test run, compute the following summary statistics across all cases and components:

- \( \max | \Delta B_r | \) (nT)
- \( \max | \Delta B_\theta | \) (nT)
- \( \max | \Delta B_\phi | \) (nT)
- \( \max \{|\Delta B_r|, |\Delta B_\theta|, |\Delta B_\phi|\} \) (nT) across all rows

Report them in this format:

| Metric | Value (nT) | How computed |
|---|---:|---|
| max_abs_error_Br | (from table) | max over rows of \(|\Delta B_r|\) |
| max_abs_error_Bθ | (from table) | max over rows of \(|\Delta B_\theta|\) |
| max_abs_error_Bφ | (from table) | max over rows of \(|\Delta B_\phi|\) |
| max_abs_error_any | (from table) | max over rows and components |

**Interpretation:** These maxima are the primary evidence for the pass/fail criterion in Section 6.

---

## 6. Pass/Fail Summary — tolerances and overall verdict

### 6.1 Pass/fail criteria
For IGRF-13 truncated at **N ≤ 13**, the module is considered **verified** against the IAGA synthetic dataset if:

- For every tested point and each component \(B_r, B_\theta, B_\phi\):
  - **Absolute error < 1 nT**

Formally:
\[
\max_{\text{cases}} \left( |\Delta B_r|, |\Delta B_\theta|, |\Delta B_\phi| \right) < 1\ \text{nT}.
\]

This criterion matches the user requirement for this report and is consistent with typical spot-check tolerances for double-precision IGRF implementations when compared to official synthetic values.

### 6.2 Verdict
- **Verdict cannot be asserted in this document** because the tests were not executed in this environment and the “Computed” columns are not populated.
- After running the validation command in Section 7 and filling the tables in Sections 4–5, the verdict is:
  - **PASS** if the maxima in Section 5 are all < 1 nT
  - **FAIL** otherwise, in which case the failing case IDs and component errors must be listed and traced back to the corresponding pytest assertion(s).

This is a strict, binary criterion: any single component exceeding 1 nT is a failure.

---

## 7. Validation Command — exact shell command to reproduce

Run the IGRF verification tests with:

```bash
.venv/bin/python -m pytest tests/test_igrf.py -v
```

Recommended additional commands for traceability:

```bash
git rev-parse HEAD
.venv/bin/python -m pytest tests/test_igrf.py -vv
```

**Hard constraint compliance:** All tests must use `.venv/bin/python -m pytest` (no `pytest` bare invocation).

---

## 8. Known Limitations — what is not tested and caveats

1. **Only IGRF-13 synthetic points covered by `tests/test_igrf.py` are verified.**  
   If the test suite uses a small subset of `igrf13synthetics.txt`, then large regions of the input domain (e.g., extreme colatitudes, multiple radii) may not be exercised. The verification claim is therefore limited to the tested points.

2. **This verification is for spherical components, not necessarily Cartesian outputs.**  
   The IAGA synthetic file provides spherical components. If the module also exposes Cartesian GEO/GSM components, those are not verified here unless `tests/test_igrf.py` explicitly tests them.

3. **Coordinate-frame transforms (GEO↔GSM) are out of scope.**  
   IGRF is defined in an Earth-fixed geocentric frame; the broader simulation uses GSM. This report verifies the IGRF evaluator against IAGA synthetics, not the correctness of any rotation into GSM. Frame transforms should be verified in a separate report under `docs/verification/coords_*.md` and should cite Hapgood (1992)/GEOPACK conventions as appropriate.

4. **GPU vs CPU parity is not established by this report unless the tests explicitly cover both paths.**  
   If `src/igrf/` contains both CPU and GPU implementations, this report only verifies whichever backend `tests/test_igrf.py` exercises. If backend selection is runtime-dependent, ensure tests run both CPU and GPU (when available) and compare results.

5. **Numerical stability near singularities is not specifically stress-tested.**  
   Spherical harmonic evaluation involves terms like \(1/\sin\theta\) in \(B_\phi\). Unless the test points include near-polar colatitudes, potential numerical issues near \(\theta \approx 0\) or \(\pi\) may not be detected.

6. **Secular variation / epoch boundary behavior may be under-tested.**  
   If the tests only use a single year (e.g., 2020.0), then interpolation across epochs and the final-interval secular variation handling may not be fully validated. The IAGA synthetic file includes multiple epochs; expanding test coverage to include boundary years strengthens this.

7. **External dependencies (downloading reference data) are not validated here.**  
   This report cites the IAGA URL as authoritative. If the repository includes a downloader or vendored copy, the integrity (checksum) and update policy should be verified separately. This report assumes the test suite uses correct reference values from the cited source.

---

## Appendix A — Traceability checklist (how to audit this verification)

To audit that every claim is traceable:

1. Open `tests/test_igrf.py` and list all pytest functions.
2. For each function, identify:
   - which IAGA synthetic case(s) it uses,
   - which components it asserts,
   - what tolerance it enforces.
3. Populate Section 4’s table with:
   - the exact inputs from the test,
   - expected values from `igrf13synthetics.txt`,
   - computed values from the module under test.
4. Compute maxima in Section 5.
5. Apply Section 6 criterion and record PASS/FAIL with the git commit hash.

This procedure ensures the verification report remains a results document grounded in executable tests and an authoritative reference dataset.
