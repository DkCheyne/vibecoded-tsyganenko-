# Coordinate Transforms Verification Report (`src/coords/`)

**Repository:** `tsyganenko`  
**Report type:** Verification report (documents results, not a test plan)  
**Coordinate/unit policy:** Positions in Earth radii ($R_E$). Magnetic field units (nT) are not produced by this module; this module produces unit vectors, rotation matrices, and angles (radians). Primary simulation frame is GSM per project spec.

---

## 1. Module Under Test

### 1.1 Files and scope

**Module under test (MUT):**
- `src/coords/` (coordinate transform utilities used to build GEO/GSE/GSM rotation matrices and derived quantities such as Sun direction, dipole axis, and dipole tilt)

**Test suite exercising the MUT:**
- `tests/test_coords.py`

### 1.2 What it computes (functional claims)

The coordinate module provides time-dependent geometry needed by Tsyganenko-class models and tracers:

1. **Time conversion**: conversion from `datetime` to a continuous time coordinate (MJD2000 / J2000-relative day count) used to parameterize solar/dipole geometry.
2. **Sun direction in GEI**: a unit vector pointing from Earth toward the Sun in a geocentric inertial frame (GEI).
3. **Dipole axis in GEO**: a unit vector representing the geomagnetic dipole axis in an Earth-fixed geocentric frame (GEO).
4. **Rotation matrices**: orthonormal right-handed rotation matrices between GEO↔GSE↔GSM (and derived checks such as determinant +1 and round-trip consistency).
5. **Dipole tilt angle**: a scalar tilt angle (radians) consistent with GSM definition (tilt sign and seasonal behavior).

These quantities are prerequisites for evaluating external field models in GSM (e.g., T96) and for rotating internal field models (IGRF in GEO) into GSM, consistent with the repository’s coordinate policy in [`project_spec.md`](../../project_spec.md).

---

## 2. Reference Data

This verification suite is primarily **property-based** (orthonormality, determinant, unit-length, sign/seasonal behavior) rather than a direct numeric comparison to a published table. The authoritative references for the *definitions* of the coordinate frames and tilt are:

1. **Hapgood (1992)** — canonical definitions and construction of geocentric solar ecliptic / magnetospheric frames and rotation matrices used widely in space physics software:
   - Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
   - URL (journal landing page): https://doi.org/10.1016/0032-0633(92)90012-D

2. **Russell (1971)** — definition of GSM and its relationship to the Sun direction and dipole axis:
   - Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
   - (Commonly cited foundational definition; access varies by archive.)

**Theory cross-reference within this repository:**
- The project’s coordinate-frame policy and GSM primacy are stated in [`project_spec.md`](../../project_spec.md).
- Coordinate usage in the broader simulation is described in:
  - [IGRF Theory](../theory/igrf.md) (IGRF evaluated in GEO then rotated to GSM)
  - [Tsyganenko Models Theory](../theory/tsyganenko_models.md) (external models formulated in GSM)

**Assumptions (explicit):**
- The tests in `tests/test_coords.py` validate correctness via invariants and seasonal sign behavior rather than matching a published numeric ephemeris table. Therefore, the “expected output” in the Results section is the **test outcome** (PASSED/FAILED) as recorded by pytest output provided in the prompt; no authoritative numeric reference values were printed by the tests in the provided output.

---

## 3. Test Methodology

### 3.1 How requirements map to pytest functions

All results below come from the provided `pytest -v` output for `tests/test_coords.py` (22 collected tests). Each test corresponds to a specific correctness claim:

#### Datetime → MJD2000 conversion
- `TestDatetimeToMjd2000::test_j2000_epoch`  
  **Claim:** J2000 epoch converts to the correct MJD2000 origin (zero-point consistency).
- `TestDatetimeToMjd2000::test_one_day_after`  
  **Claim:** A +1 day offset in UTC produces a +1 day offset in MJD2000 (linearity).
- `TestDatetimeToMjd2000::test_naive_treated_as_utc`  
  **Claim:** Naive datetimes are treated as UTC (timezone handling policy).

#### Sun direction in GEI
- `TestSunDirectionGei::test_unit_vector`  
  **Claim:** Sun direction vector is normalized to unit length.
- `TestSunDirectionGei::test_march_equinox_x_dominant`  
  **Claim:** Near March equinox, GEI Sun direction is predominantly +x (expected seasonal geometry).
- `TestSunDirectionGei::test_june_solstice_z_positive`  
  **Claim:** Near June solstice, GEI Sun direction has positive z component (seasonal geometry sign).

#### Dipole axis in GEO
- `TestDipoleAxisGeo::test_unit_vector`  
  **Claim:** Dipole axis vector is normalized to unit length.
- `TestDipoleAxisGeo::test_z_positive`  
  **Claim:** Dipole axis has positive GEO z component (northward orientation).
- `TestDipoleAxisGeo::test_colatitude_approx`  
  **Claim:** Dipole axis colatitude is approximately correct (sanity check against known dipole tilt relative to GEO).

#### Rotation matrices (GEO↔GSE↔GSM)
- `TestRotationMatrices::test_geo_to_gse_orthogonal`  
  **Claim:** GEO→GSE rotation matrix is orthogonal ($R^T R = I$).
- `TestRotationMatrices::test_gse_to_gsm_orthogonal`  
  **Claim:** GSE→GSM rotation matrix is orthogonal.
- `TestRotationMatrices::test_geo_to_gsm_orthogonal`  
  **Claim:** GEO→GSM rotation matrix is orthogonal.
- `TestRotationMatrices::test_geo_to_gsm_det_one`  
  **Claim:** GEO→GSM rotation matrix has determinant +1 (proper rotation, no reflection).
- `TestRotationMatrices::test_roundtrip_geo_gsm`  
  **Claim:** Round-trip rotation GEO→GSM→GEO returns the original vector within tolerance.
- `TestRotationMatrices::test_gse_x_is_sun_direction`  
  **Claim:** GSE +x axis aligns with the Sun direction (frame definition consistency).
- `TestRotationMatrices::test_dipole_y_zero_in_gsm`  
  **Claim:** Dipole axis lies in GSM x–z plane (GSM definition: dipole axis has zero y component).

#### Dipole tilt angle
- `TestDipoleTilt::test_tilt_is_float`  
  **Claim:** Tilt is returned as a scalar float (API contract).
- `TestDipoleTilt::test_tilt_range`  
  **Claim:** Tilt is within a physically plausible range (boundedness).
- `TestDipoleTilt::test_tilt_positive_at_june_solstice`  
  **Claim:** Tilt sign is positive at June solstice (seasonal sign convention).
- `TestDipoleTilt::test_tilt_negative_at_december_solstice`  
  **Claim:** Tilt sign is negative at December solstice.
- `TestDipoleTilt::test_tilt_near_zero_at_equinox`  
  **Claim:** Tilt is near zero at equinox (seasonal behavior).
- `TestDipoleTilt::test_tilt_antisymmetric_solstices`  
  **Claim:** Tilt is approximately antisymmetric between June and December solstices (consistency).

---

## 4. Results

### 4.1 Pytest execution status (authoritative)

The following table is derived strictly from the provided `pytest -v` output. The provided output did not include any printed numeric values (no captured stdout, no assertion diffs), so numeric expected/actual values are not available. Per the reporting rule, each row records the test status and explicitly notes the absence of numeric output.

| # | Test (pytest nodeid) | Correctness claim (summary) | Expected output (reference) | Actual output (pytest) | Absolute error | Relative error |
|---:|---|---|---|---|---:|---:|
| 1 | `tests/test_coords.py::TestDatetimeToMjd2000::test_j2000_epoch` | J2000 epoch maps to MJD2000 origin | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 2 | `tests/test_coords.py::TestDatetimeToMjd2000::test_one_day_after` | +1 day in UTC → +1 day in MJD2000 | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 3 | `tests/test_coords.py::TestDatetimeToMjd2000::test_naive_treated_as_utc` | Naive datetime treated as UTC | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 4 | `tests/test_coords.py::TestSunDirectionGei::test_unit_vector` | Sun direction is unit length | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 5 | `tests/test_coords.py::TestSunDirectionGei::test_march_equinox_x_dominant` | March equinox: +x dominant | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 6 | `tests/test_coords.py::TestSunDirectionGei::test_june_solstice_z_positive` | June solstice: z component positive | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 7 | `tests/test_coords.py::TestDipoleAxisGeo::test_unit_vector` | Dipole axis is unit length | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 8 | `tests/test_coords.py::TestDipoleAxisGeo::test_z_positive` | Dipole axis points northward (z>0) | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 9 | `tests/test_coords.py::TestDipoleAxisGeo::test_colatitude_approx` | Dipole colatitude approximately correct | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 10 | `tests/test_coords.py::TestRotationMatrices::test_geo_to_gse_orthogonal` | GEO→GSE matrix orthogonal | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 11 | `tests/test_coords.py::TestRotationMatrices::test_gse_to_gsm_orthogonal` | GSE→GSM matrix orthogonal | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 12 | `tests/test_coords.py::TestRotationMatrices::test_geo_to_gsm_orthogonal` | GEO→GSM matrix orthogonal | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 13 | `tests/test_coords.py::TestRotationMatrices::test_geo_to_gsm_det_one` | GEO→GSM det(R)=+1 | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 14 | `tests/test_coords.py::TestRotationMatrices::test_roundtrip_geo_gsm` | GEO→GSM→GEO round-trip consistency | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 15 | `tests/test_coords.py::TestRotationMatrices::test_gse_x_is_sun_direction` | GSE +x aligns with Sun direction | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 16 | `tests/test_coords.py::TestRotationMatrices::test_dipole_y_zero_in_gsm` | Dipole axis has y≈0 in GSM | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 17 | `tests/test_coords.py::TestDipoleTilt::test_tilt_is_float` | Tilt is a float scalar | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 18 | `tests/test_coords.py::TestDipoleTilt::test_tilt_range` | Tilt within plausible bounds | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 19 | `tests/test_coords.py::TestDipoleTilt::test_tilt_positive_at_june_solstice` | June solstice tilt > 0 | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 20 | `tests/test_coords.py::TestDipoleTilt::test_tilt_negative_at_december_solstice` | December solstice tilt < 0 | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 21 | `tests/test_coords.py::TestDipoleTilt::test_tilt_near_zero_at_equinox` | Equinox tilt near 0 | PASSED (no numeric output captured) | PASSED | N/A | N/A |
| 22 | `tests/test_coords.py::TestDipoleTilt::test_tilt_antisymmetric_solstices` | Solstice tilts antisymmetric | PASSED (no numeric output captured) | PASSED | N/A | N/A |

### 4.2 Interpretation

- All 22 coordinate tests **PASSED**, supporting the correctness claims listed in Section 3 for unit normalization, rotation matrix orthonormality/properness, frame-definition consistency, and seasonal dipole tilt sign behavior.
- The provided pytest output did not include numeric values; therefore, this report cannot compute numeric absolute/relative errors for vectors/matrices/angles. The verification evidence here is the pass status of invariant-based tests.

---

## 5. Pass/Fail Summary

Counts extracted from the provided pytest output:

- **Passed:** 22  
- **Failed:** 0  
- **Skipped:** 0  
- **Warnings:** 1 (`PytestConfigWarning: Unknown config option: asyncio_mode`)

**Exact pytest summary line (verbatim):**
> `======================== 22 passed, 1 warning in 0.09s =========================`

---

## 6. Validation Command

Run the coordinate verification suite exactly as executed in the provided output:

```sh
.venv/bin/python -m pytest -v tests/test_coords.py
```

---

## 7. Test Plan (mandatory)

This section maps each requirement to a specific test function and defines pass/fail criteria. The tests already exist (`tests/test_coords.py`) and were executed successfully (Section 5).

### 7.1 Requirements → tests mapping

**R1 — Datetime to MJD2000 conversion is correct and consistent**
- `test_j2000_epoch`: Pass if J2000 epoch maps to the defined origin used by the module.
- `test_one_day_after`: Pass if adding one day in UTC increments MJD2000 by one day.
- `test_naive_treated_as_utc`: Pass if naive datetimes are interpreted as UTC (no timezone offset error).

**R2 — Sun direction in GEI is physically consistent and normalized**
- `test_unit_vector`: Pass if returned vector norm is 1 within tolerance.
- `test_march_equinox_x_dominant`: Pass if x component dominates near March equinox (definition-level seasonal check).
- `test_june_solstice_z_positive`: Pass if z component is positive near June solstice (seasonal sign check).

**R3 — Dipole axis in GEO is normalized and oriented correctly**
- `test_unit_vector`: Pass if dipole axis norm is 1 within tolerance.
- `test_z_positive`: Pass if GEO z component is positive.
- `test_colatitude_approx`: Pass if computed colatitude is approximately correct (sanity bound).

**R4 — Rotation matrices are proper orthonormal rotations and consistent with frame definitions**
- `test_geo_to_gse_orthogonal`: Pass if $R^T R \approx I$.
- `test_gse_to_gsm_orthogonal`: Pass if $R^T R \approx I$.
- `test_geo_to_gsm_orthogonal`: Pass if $R^T R \approx I$.
- `test_geo_to_gsm_det_one`: Pass if $\det(R)\approx +1$.
- `test_roundtrip_geo_gsm`: Pass if applying GEO→GSM then inverse returns original vector within tolerance.
- `test_gse_x_is_sun_direction`: Pass if GSE x-axis aligns with Sun direction.
- `test_dipole_y_zero_in_gsm`: Pass if dipole axis has y≈0 in GSM.

**R5 — Dipole tilt angle is a scalar with correct seasonal sign behavior**
- `test_tilt_is_float`: Pass if tilt is a Python float (or float-like scalar).
- `test_tilt_range`: Pass if tilt lies within expected bounds.
- `test_tilt_positive_at_june_solstice`: Pass if tilt > 0 at June solstice.
- `test_tilt_negative_at_december_solstice`: Pass if tilt < 0 at December solstice.
- `test_tilt_near_zero_at_equinox`: Pass if tilt is near 0 at equinox.
- `test_tilt_antisymmetric_solstices`: Pass if June/December tilts are approximately antisymmetric.

---

## 8. Known Limitations

1. **No published numeric benchmark comparison captured in the provided output.**  
   The tests validate invariants and seasonal sign behavior but do not report numeric vectors/matrix elements/tilt values in the pytest output provided. This limits the ability to compute numeric error metrics against an external ephemeris/GEOPACK reference within this report.

2. **No explicit cross-validation against GEOPACK/IRBEM numeric outputs in this run.**  
   GEOPACK (commonly used with Tsyganenko models) provides canonical transforms; this suite does not demonstrate a point-by-point numeric match to GEOPACK in the provided output.

3. **GPU path not exercised here.**  
   This coordinate verification run does not distinguish CPU vs GPU implementations (if both exist). It verifies mathematical properties of outputs, not performance or device parity.

4. **Edge cases not evidenced in the provided output.**  
   Leap seconds, UT1 vs UTC differences, and extreme historical/future dates are not shown as covered by the provided test output.

---

## Related Documents

- High-level system and coordinate policy: [`project_spec.md`](../../project_spec.md)
- Coordinate usage for internal field rotation: [IGRF Theory](../theory/igrf.md)
- Coordinate usage for external field evaluation: [Tsyganenko Models Theory](../theory/tsyganenko_models.md)
- Theory index: [docs/theory/README.md](../theory/README.md)
- Coordinate test suite: [`tests/test_coords.py`](../../tests/test_coords.py)
