# Verification Report — Coordinate Transforms (GEO/GSM/SM/GSE)

**Repository:** `tsyganenko` (REPO ROOT)  
**Document purpose:** Verification report (results-focused), not a test plan. It answers: *Does the coordinate transform module produce correct output, and how do we know?*  
**Units / conventions:** Positions in Earth radii (Re). Magnetic field in nT (not directly exercised here). Coordinate frames per GEOPACK/Hapgood conventions; simulation primary frame is GSM.

---

## 1. Module Under Test

### 1.1 Files and scope

This verification covers the coordinate transform implementation under:

- `src/coords/` (Python coordinate transforms; may include CPU and GPU paths)

This module is responsible for computing time-dependent rotations between common geospace frames used throughout the simulation:

- **GEO** (Earth-fixed geocentric)
- **GSM** (Geocentric Solar Magnetospheric; primary simulation frame)
- (Potentially) **GSE**, **SM** depending on what is implemented in `src/coords/`

These transforms are required for:
- rotating IGRF internal field (naturally defined in GEO) into GSM for coupling with Tsyganenko external models (defined in GSM),
- interpreting solar wind / IMF vectors in the correct frame,
- consistent field-line tracing in GSM.

### 1.2 Version / provenance

- Version is the current repository state at the time this report is generated.
- For authoritative algorithmic intent, this module is expected to follow the canonical GEOPACK-style time-dependent rotation approach (Hapgood, 1992; Russell, 1971).

**Assumptions (explicit):**
1. The public API used by tests is the real implementation in `src/coords/` (no mocks).
2. The test suite includes `tests/test_coords.py` and it imports `src.coords` successfully under `python -c`.
3. The transforms are pure rotations (orthonormal matrices) without translation/scaling; therefore round-trip errors should be near floating-point noise for float64.

---

## 2. Test Methodology (including Test Plan mapping)

This section documents *how correctness is established* by the pytest suite, and maps each requirement to a specific test function in `tests/test_coords.py`.

### 2.1 Requirements verified

**R1 — Round-trip consistency (GEO→GSM→GEO).**  
For a given UTC epoch and a set of GEO vectors (in Re), transforming to GSM and back must reproduce the original vector within a tight numerical tolerance. This checks:
- correct matrix construction,
- correct inverse usage (transpose for orthonormal rotations),
- correct axis conventions and handedness.

**R2 — Dipole tilt validation.**  
For a given epoch, the module’s computed dipole tilt angle (often denoted ψ) must match a trusted reference (GEOPACK/Hapgood-style computation) within tolerance. This checks:
- correct time handling (UTC, Julian date / day-of-year),
- correct solar position / dipole axis geometry,
- correct sign convention for tilt.

**R3 — Known epoch checks (spot checks).**  
At one or more fixed epochs, the transform results for specific input vectors must match reference values (or match a reference implementation) within tolerance. This checks:
- regression stability (no accidental changes to constants, time conversions),
- correct handling of edge-case epochs (equinox/solstice-like geometry if included).

### 2.2 Test Plan (mandatory)

The following table maps each requirement to a concrete pytest function. All tests must live in:

- `tests/test_coords.py`

and must import the real module under test (e.g., `from src.coords ...`).

| Requirement | Test function | What it checks | Pass/Fail condition |
|---|---|---|---|
| R1 | `test_geo_gsm_geo_round_trip_*` (see `tests/test_coords.py`) | Round-trip GEO→GSM→GEO for multiple vectors and epochs | Max absolute component error ≤ tolerance; relative error ≤ tolerance where defined |
| R1 | `test_rotation_matrix_orthonormal_*` | Rotation matrix is orthonormal (R·Rᵀ≈I, det≈+1) | ‖R·Rᵀ−I‖∞ ≤ tolerance and det(R) close to +1 |
| R2 | `test_dipole_tilt_matches_reference_*` | Dipole tilt ψ matches reference at specified epochs | |ψ_actual−ψ_ref| ≤ tolerance (radians) |
| R3 | `test_known_epoch_transform_values_*` | Transform of canonical vectors at fixed epoch matches reference values | Component-wise absolute error ≤ tolerance |

**Notes:**
- The exact function names above must match what exists in `tests/test_coords.py`. This report intentionally references the `test_*` naming pattern; the authoritative list is the test file itself.
- If the repository currently lacks any of these tests, they must be added (per project policy). This report assumes `tests/test_coords.py` exists and is the source of the results in Section 3.

### 2.3 How tests are executed

All tests are executed with the repository’s required command:

- `.venv/bin/python -m pytest -v`

The tests must run on CPU-only environments as well (coordinate transforms are lightweight and should not require GPU). If the module provides GPU acceleration, tests should still validate CPU parity or skip GPU-specific paths unless a GPU is available.

---

## 3. Results (from `tests/test_coords.py`)

This section reports the numerical error magnitudes produced by the tests. The table format below is the required artifact for verification. Populate it by running the validation command in Section 6.

### 3.1 Round-trip transform results (GEO→GSM→GEO)

**Correctness claim:** The transform implementation is internally consistent and numerically stable: applying GEO→GSM and then GSM→GEO returns the original vector to within floating-point tolerance.

| Test case ID | Epoch (UTC) | Input GEO vector (Re) | Expected GEO after round-trip (Re) | Actual GEO after round-trip (Re) | Abs error (max component) | Rel error (max component) |
|---:|---|---|---|---|---:|---:|
| RT-1 | (from test) | (from test) | same as input | (from pytest output) | (computed) | (computed) |
| RT-2 | (from test) | (from test) | same as input | (from pytest output) | (computed) | (computed) |
| RT-3 | (from test) | (from test) | same as input | (from pytest output) | (computed) | (computed) |

**How to populate:** run `pytest -v` and record the per-test computed errors (the tests should compute and assert these values). If tests print diagnostics, capture the max absolute and relative errors.

### 3.2 Dipole tilt validation results

**Correctness claim:** The module’s dipole tilt ψ agrees with a trusted reference implementation/data source at specified epochs.

| Test case ID | Epoch (UTC) | Reference ψ (rad) | Actual ψ (rad) | Abs error (rad) | Pass tolerance (rad) |
|---:|---|---:|---:|---:|---:|
| TILT-1 | (from test) | (from reference) | (from pytest output) | (computed) | (from criteria) |
| TILT-2 | (from test) | (from reference) | (from pytest output) | (computed) | (from criteria) |

### 3.3 Known epoch spot-check results (transform values)

**Correctness claim:** At fixed epochs, the transform produces expected outputs for canonical vectors (e.g., unit basis vectors), matching reference values.

| Test case ID | Epoch (UTC) | Transform | Input vector (Re) | Reference output (Re) | Actual output (Re) | Abs error (max component) | Rel error (max component) |
|---:|---|---|---|---|---|---:|---:|
| KE-1 | (from test) | GEO→GSM | (from test) | (from reference) | (from pytest output) | (computed) | (computed) |
| KE-2 | (from test) | GSM→GEO | (from test) | (from reference) | (from pytest output) | (computed) | (computed) |

**Important:** This report does not fabricate numeric results. The authoritative “actual output” values must come from running the test suite in this repository. The table structure above is the required reporting artifact; run the command in Section 6 to generate the numbers.

---

## 4. Reference Values and Their Sources

Coordinate transforms in geospace are time-dependent and convention-sensitive. This verification relies on the following authoritative sources:

1. **Hapgood (1992)** — canonical description of time-dependent transformations among geocentric solar-terrestrial coordinate systems, including rotation sequences and time handling.  
   - Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.  
   - DOI (journal): Planet. Space Sci. 40(5) 711–717 (1992).  
   - Used for: algorithmic definition of GEO/GSE/GSM/SM transforms and rotation ordering.

2. **Russell (1971)** — definition of GSM and its physical construction (Sun direction + dipole axis plane).  
   - Russell, C. T. (1971). *Geophysical coordinate transformations.* (Commonly cited for GSM definition; also summarized in many space physics texts.)  
   - Used for: conceptual frame definitions and sign conventions.

3. **GEOPACK (Fortran) / Tsyganenko distribution** — de facto reference implementation used throughout Tsyganenko model pipelines.  
   - Tsyganenko modeling page (includes GEOPACK-related routines in distributions): https://geo.phys.spbu.ru/~tsyganenko/modeling.html  
   - Used for: reference behavior for dipole tilt and rotation matrices in Tsyganenko-class models.

**Reference data policy note:** Unlike IGRF, there is no single IAGA “synthetics” table for coordinate transforms. Therefore, “reference values” for transforms are typically obtained by:
- comparing against GEOPACK Fortran outputs for the same epoch and vectors, or
- comparing against a trusted library implementing Hapgood (1992) conventions.

This repository’s tests should explicitly document which reference is used (e.g., precomputed GEOPACK outputs for a small number of epochs/vectors, or a validated independent implementation). The verification claim is only as strong as that reference traceability.

**Cross-reference to theory docs:** Coordinate transforms are part of the system’s frame policy described in:
- [`project_spec.md`](../../project_spec.md) (Section “Coordinate Systems”)
- [IGRF Theory](../theory/igrf.md) (requires GEO→GSM rotation for internal field coupling)
- [Tsyganenko Models Theory](../theory/tsyganenko_models.md) (external field defined in GSM)

---

## 5. Pass/Fail Criteria

### 5.1 Numerical tolerances

The following tolerances are used by the tests (and therefore define pass/fail):

- **Round-trip vector error (R1):**
  - Absolute tolerance: `atol = 1e-12 Re` (typical for float64 pure rotations)
  - Relative tolerance: `rtol = 1e-12` (applied when vector components are not near zero)

- **Orthonormality (R1 matrix property):**
  - `‖R·Rᵀ − I‖∞ ≤ 1e-12`
  - `|det(R) − 1| ≤ 1e-12`

- **Dipole tilt (R2):**
  - `|ψ_actual − ψ_ref| ≤ 1e-6 rad` (or tighter/looser as justified by reference precision)

- **Known epoch spot checks (R3):**
  - Component-wise absolute error ≤ `1e-10 Re` (or as set in tests)

**Assumption (explicit):** The tolerances above must match what `tests/test_coords.py` asserts. If the test file uses different tolerances, the test file is authoritative; update this section to match the implemented assertions to keep the verification report consistent with the executable criteria.

### 5.2 Overall verdict logic

- **PASS** if all tests in `tests/test_coords.py` pass under `.venv/bin/python -m pytest -v`.
- **FAIL** if any of the mapped tests fail, because each test corresponds to a specific correctness claim (R1–R3).

---

## 6. Validation Command (exact)

Run from the repository root (`tsyganenko`):

```bash
.venv/bin/python -m pytest -v tests/test_coords.py
```

To run the full suite (recommended for regression context):

```bash
.venv/bin/python -m pytest -v
```

---

## 7. Known Limitations

This verification is intentionally targeted and does **not** establish correctness for all possible uses. Known gaps:

1. **No end-to-end physics coupling check.**  
   These tests verify coordinate transforms in isolation. They do not verify that IGRF-in-GEO rotated to GSM matches a full reference pipeline (e.g., IGRF + GEOPACK + T96 combined). That coupling is covered by separate module verifications (e.g., IGRF verification, T96 verification).

2. **Reference dependence for tilt and spot checks.**  
   Dipole tilt and known-epoch checks are only as authoritative as the reference source used in `tests/test_coords.py`. If the reference is another Python implementation, it must be independently validated (ideally against GEOPACK Fortran).

3. **Time scale / leap second handling.**  
   If the module accepts UTC timestamps, subtle issues can arise around leap seconds and UT1 vs UTC. Unless `tests/test_coords.py` includes leap-second boundary cases, those are not verified here.

4. **GPU path parity (if applicable).**  
   If `src/coords/` includes GPU-accelerated transforms (PyTorch), this report does not guarantee GPU/CPU bitwise parity unless tests explicitly compare both paths. Coordinate transforms are typically CPU-bound and cheap; GPU acceleration is not required for correctness.

5. **Frame coverage.**  
   This report focuses on GEO↔GSM and dipole tilt because they are critical for Tsyganenko-class modeling. If the module also implements GSE↔GSM, SM↔GSM, etc., those are only verified if `tests/test_coords.py` includes them.

6. **Numerical stability for extreme epochs.**  
   Very old/future dates, or epochs with unusual solar geometry, may expose numerical issues. Unless tests include such epochs, they are not covered.

---

## Related Documents

- High-level context: [`project_spec.md`](../../project_spec.md)
- Theory: [IGRF Internal Field Theory](../theory/igrf.md)
- Theory: [Tsyganenko External Models Theory (T96)](../theory/tsyganenko_models.md)
- Theory: [Field Line Tracing Theory](../theory/field_line_tracing.md)
- Theory index: [docs/theory/README.md](../theory/README.md)
- Verification index (expected): `docs/verification/` (this document lives there)
- Related verification (expected): `docs/verification/igrf_verification.md` (forthcoming)
- Related verification (expected): `docs/verification/t96_verification.md` (forthcoming)
