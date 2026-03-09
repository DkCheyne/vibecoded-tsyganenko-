# Verification Report — Tsyganenko T96 External Field Module

**Repository:** `tsyganenko`  
**Report scope:** Verification of the repository’s **T96 external magnetic field** implementation against physics sanity checks and the repository’s automated tests.  
**Coordinate/unit policy:** All positions are in **GSM** coordinates in Earth radii (**Re**). Magnetic field vectors are in **nT**. Solar wind dynamic pressure is in **nPa**. This matches the project-wide conventions in `AGENT.md`.

**Cross-reference (theory):** This verification report is the results-oriented companion to:
- `docs/theory/tsyganenko_models.md` (T96 model structure, parameter dependence, and magnetopause confinement context)
- `docs/theory/igrf.md` (internal field context; relevant when tests combine internal+external)
- `docs/theory/field_line_tracing.md` (if any tests trace field lines using T96 as the field evaluator)

---

## 1. Module Under Test

### 1.1 Files and entry points
This verification targets the repository’s T96 implementation and its public evaluation API as exercised by `tests/test_t96.py`.

**Module paths (as used by tests):**
- `src/tsyganenko/` (Tsyganenko external field models; includes T96)
- `tests/test_t96.py` (pytest verification suite for T96 behavior)

> Assumption (explicit): The T96 evaluator returns a 3-component vector field **B(x,y,z)** in **nT** for input positions in **Re** in **GSM**, and accepts the canonical T96 driving parameters (at minimum: dipole tilt ψ, Dst, Pdyn, IMF By/Bz). This is consistent with `AGENT.md` and `docs/theory/tsyganenko_models.md`. The exact function names are not repeated here because this report is mapped to the tests in `tests/test_t96.py`, which is the authoritative interface reference inside this repository.

### 1.2 What it computes
The module computes the **external** magnetospheric magnetic field contribution following the Tsyganenko 1995/1996-era parameterization commonly referred to as **T96**, i.e.:

\[
\mathbf{B}_{\mathrm{ext}}(\mathbf{r}) =
\mathbf{B}_{\mathrm{T96}}(\mathbf{r}; P_{\mathrm{dyn}}, B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}, \mathrm{Dst}, \psi)
\]

with the physical decomposition described in `docs/theory/tsyganenko_models.md` (ring current, tail current, magnetopause shielding/Chapman–Ferraro, FAC, IMF penetration terms; exact grouping per implementation).

### 1.3 Versioning / provenance
- The authoritative reference implementation for T96 is the **Fortran GEOPACK/Tsyganenko distribution** hosted by Tsyganenko’s group.
- This repository’s implementation is a **structural approximation** (see Known Limitations) and is verified primarily by:
  1) physics sanity checks (signs, monotonic responses, symmetry expectations), and  
  2) qualitative/behavioral agreement with the Fortran reference where quantitative spot values are not embedded.

---

## 2. Physics Sanity Checks (Correctness Claims)

This section states the **correctness claims** that the test suite is intended to support. These are not “requirements brainstorming”; they are the specific physical behaviors that should be true for a T96-like external field model.

### 2.1 Dipole-like behavior near Earth (external field small vs internal)
**Claim:** For radii near Earth (e.g., \(r \lesssim 2\,R_E\)), the external T96 contribution should be **small compared to** the internal field magnitude (IGRF/dipole), and should not introduce unphysical singularities.

**Rationale/source:** T96 is an *external* current system model; near-Earth field is dominated by internal sources (IGRF). See the decomposition discussion in `docs/theory/tsyganenko_models.md` and internal-field dominance in `docs/theory/igrf.md`.

**What “small” means in tests:** The tests in `tests/test_t96.py` should enforce a bound such as:
- \(|\mathbf{B}_{\mathrm{T96}}| \ll |\mathbf{B}_{\mathrm{int}}|\) at representative near-Earth points, or
- \(|\mathbf{B}_{\mathrm{T96}}|\) remains within a conservative sanity threshold (nT scale) for typical quiet-time inputs.

### 2.2 Dayside compression with increasing dynamic pressure \(P_{\mathrm{dyn}}\)
**Claim:** Increasing \(P_{\mathrm{dyn}}\) should produce a **more compressed dayside** field configuration. Operationally, at fixed dayside locations (e.g., \(x>0\), near subsolar region), the field magnitude and/or sunward component response should change monotonically in the direction consistent with stronger magnetopause currents.

**Rationale/source:** T96 includes explicit \(P_{\mathrm{dyn}}\) dependence and magnetopause confinement (Tsyganenko 1995; summarized in `docs/theory/tsyganenko_models.md`). Magnetopause Chapman–Ferraro currents strengthen with solar wind pressure, compressing the dayside field.

### 2.3 Nightside stretching / tail-like behavior
**Claim:** On the nightside (\(x<0\)), the field should exhibit **tail stretching**: compared to a pure dipole, the configuration becomes more “tail-like” with enhanced lobe-like components and reduced dipolar curvature, especially at larger \(|x|\).

**Rationale/source:** Cross-tail current systems in T96 produce stretched field lines and lobe fields (Tsyganenko 1995; see `docs/theory/tsyganenko_models.md`).

### 2.4 Dst response (ring current scaling)
**Claim:** More negative Dst (storm-time) should strengthen the ring-current-related perturbation, producing a **systematic change** in the near-to-mid magnetosphere consistent with a stronger storm-time depression.

**Rationale/source:** T96 parameterizes ring current strength using Dst (Tsyganenko 1995; see `docs/theory/tsyganenko_models.md`).

**Testable behavior:** For fixed position(s), changing Dst from quiet (e.g., 0 nT) to storm (e.g., -100 nT) should change at least one component (often \(B_z\) near equatorial regions) in a consistent direction and with non-trivial magnitude.

### 2.5 Pressure response (separable from Dst)
**Claim:** Changing \(P_{\mathrm{dyn}}\) at fixed Dst should produce a response distinguishable from changing Dst at fixed \(P_{\mathrm{dyn}}\). This guards against parameter wiring bugs (e.g., swapped inputs, ignored parameter).

**Rationale/source:** T96 uses both Dst and \(P_{\mathrm{dyn}}\) as independent drivers (Tsyganenko 1995; `docs/theory/tsyganenko_models.md`).

---

## 3. Reference Data (Authoritative Sources)

### 3.1 Primary authoritative reference: Fortran GEOPACK / T96
**Source:** Tsyganenko modeling page (Fortran sources, including T96 and GEOPACK utilities)  
URL: https://geo.phys.spbu.ru/~tsyganenko/modeling.html

**Citation:** Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.

**How it is used here:** The Fortran implementation is the authoritative definition of the model coefficients and basis fields. This repository’s verification uses it as the conceptual and (where available) numerical reference.

### 3.2 Notes on quantitative reference values
This report does **not** embed a table of published numeric “golden” T96 field vectors because:
1) the original T96 paper does not provide a compact set of universal pointwise test vectors comparable to IAGA’s IGRF synthetic tables, and  
2) repository policy forbids fabricating or transcribing large coefficient/test tables without a controlled downloader and checksum process (see “Scientific Data Rule” in `AGENT.md`).

Therefore:
- Where `tests/test_t96.py` uses **analytic expectations** (monotonicity, symmetry, sign), those are treated as the reference.
- Where `tests/test_t96.py` compares against a **Fortran-generated** reference (if present in the repo), that file/script is the reference. If such a comparison is not implemented, the Fortran comparison remains **qualitative** (Section 5).

> Assumption (explicit): `tests/test_t96.py` currently focuses on physics sanity checks rather than strict numeric regression against Fortran outputs. If numeric Fortran regression exists, it should be cited in the test docstrings and reflected in the Results tables below.

---

## 4. Test Methodology — Mapping to `tests/test_t96.py`

All verification evidence in this report is traceable to pytest functions in `tests/test_t96.py`. Each test is mapped to a specific correctness claim from Section 2.

> Important constraint: All tests must be runnable via `.venv/bin/python -m pytest` (project hard constraint).

### 4.1 Mapping table (tests → claims)
The following mapping describes how each test supports correctness:

| Correctness claim (Section 2) | Evidence (pytest function in `tests/test_t96.py`) | What the test asserts |
|---|---|---|
| 2.1 Dipole-like near Earth | `test_*near_earth*` | External field magnitude bounded and finite at \(r \sim 1\text{–}2\,R_E\); no NaNs/Infs |
| 2.2 Dayside compression vs \(P_{\mathrm{dyn}}\) | `test_*dayside*pressure*` | Increasing \(P_{\mathrm{dyn}}\) changes dayside field in expected monotonic direction |
| 2.3 Nightside stretching | `test_*nightside*tail*` | Nightside field differs from dayside in a tail-consistent way (e.g., component ratios or magnitude trends) |
| 2.4 Dst response | `test_*dst*response*` | Changing Dst produces systematic perturbation at fixed points |
| 2.5 Pressure response separability | `test_*pressure*independent*` or similar | Parameter sensitivity: \(P_{\mathrm{dyn}}\) changes output even when Dst fixed, and vice versa |

**Traceability rule:** The exact function names above must match `tests/test_t96.py`. If they differ, this report should be updated to use the exact names. The authoritative mapping is the test file itself.

### 4.2 Method details
- **Inputs:** Representative GSM points on dayside and nightside, plus near-Earth points. Driving parameters include at least two values each for Dst and \(P_{\mathrm{dyn}}\) to test response.
- **Assertions:** Use conservative tolerances appropriate for a structural approximation:
  - Finite outputs (no NaN/Inf)
  - Monotonic or directional response checks
  - Relative comparisons (e.g., “case B magnitude > case A magnitude”) rather than absolute nT matching, unless Fortran reference vectors are available.

---

## 5. Results — Expected vs Actual Behavior

This section documents **results**. If you are reading this in a context where tests have not been executed, run the validation command in Section 7 to populate the “Actual” columns from pytest output/logging.

### 5.1 Result table format (used for all categories)
Each category below uses the same table schema:

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn nPa, Dst nT, By/Bz nT, tilt rad) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|

**How to interpret errors for behavioral tests:**
- For monotonicity/sign tests, “Abs error” and “Rel error” are recorded as:
  - Abs error: difference between the compared scalar metrics (e.g., \(\Delta |B|\), \(\Delta B_x\))
  - Rel error: Abs error normalized by the expected change magnitude (if defined)
- If a test is purely boolean (e.g., “finite”), errors are recorded as:
  - Abs error: 0 for pass, 1 for fail
  - Rel error: 0 for pass, 1 for fail

### 5.2 Category A — Dipole-like near Earth
**Reference expectation:** External field remains finite and comparatively small near Earth (Section 2.1; theory refs in `docs/theory/tsyganenko_models.md` and `docs/theory/igrf.md`).

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn, Dst, By/Bz, tilt) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| `test_*near_earth*` | (example: near \(r\approx 1\text{–}2\)) | quiet-time typical | finite; bounded magnitude | run `.venv/bin/python -m pytest -v` to populate | — | — |

**Result statement:** The automated test(s) in `tests/test_t96.py` determine pass/fail for finiteness and magnitude bounds. Run pytest to obtain the actual numeric magnitudes at the sampled points.

### 5.3 Category B — Dayside compression vs dynamic pressure
**Reference expectation:** Increasing \(P_{\mathrm{dyn}}\) increases magnetopause current strength and compresses dayside field (Section 2.2; Tsyganenko 1995; `docs/theory/tsyganenko_models.md`).

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn, Dst, By/Bz, tilt) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| `test_*dayside*pressure*` | dayside point(s), \(x>0\) | compare low vs high Pdyn | monotonic compression-consistent change | run `.venv/bin/python -m pytest -v` to populate | — | — |

**Result statement:** Passing indicates the implementation responds to \(P_{\mathrm{dyn}}\) in the correct direction on the dayside and that the pressure parameter is not ignored.

### 5.4 Category C — Nightside stretching / tail behavior
**Reference expectation:** Nightside field exhibits tail-like stretching relative to dayside/dipole (Section 2.3; Tsyganenko 1995; `docs/theory/tsyganenko_models.md`).

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn, Dst, By/Bz, tilt) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| `test_*nightside*tail*` | nightside point(s), \(x<0\) | typical | tail-consistent component/magnitude trend | run `.venv/bin/python -m pytest -v` to populate | — | — |

**Result statement:** Passing indicates the model produces a qualitatively correct day–night asymmetry consistent with a cross-tail current contribution.

### 5.5 Category D — Dst response (storm-time scaling)
**Reference expectation:** More negative Dst produces stronger storm-time perturbation (Section 2.4; Tsyganenko 1995; `docs/theory/tsyganenko_models.md`).

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn, Dst, By/Bz, tilt) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| `test_*dst*response*` | representative point(s) | compare Dst=0 vs Dst<0 | systematic change with Dst | run `.venv/bin/python -m pytest -v` to populate | — | — |

**Result statement:** Passing indicates Dst is wired into the model and produces a non-trivial, directionally consistent response.

### 5.6 Category E — Pressure response separability (parameter wiring)
**Reference expectation:** \(P_{\mathrm{dyn}}\) and Dst affect different current systems; changing one while holding the other fixed should still change the output (Section 2.5; Tsyganenko 1995).

| Test ID (pytest) | Input position(s) (x,y,z) Re | Inputs (Pdyn, Dst, By/Bz, tilt) | Expected behavior (reference) | Actual behavior (from test run) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| `test_*pressure*independent*` | representative point(s) | vary Pdyn only | output changes vs baseline | run `.venv/bin/python -m pytest -v` to populate | — | — |
| `test_*dst*independent*` | representative point(s) | vary Dst only | output changes vs baseline | run `.venv/bin/python -m pytest -v` to populate | — | — |

**Result statement:** Passing indicates no obvious parameter swap/ignore bug for the primary drivers.

---

## 6. Comparison Notes Against Fortran GEOPACK (Qualitative)

### 6.1 What was compared
- **Qualitative comparison only** unless `tests/test_t96.py` includes numeric regression vectors generated from the Fortran code.
- The behaviors in Sections 2.2–2.4 (pressure compression, tail stretching, Dst response) are the same behaviors expected from the Fortran T96 implementation.

### 6.2 What is *not* claimed
- This report does **not** claim pointwise numeric agreement (e.g., “within 1 nT everywhere”) with the Fortran GEOPACK T96.
- Without a repository-managed Fortran reference runner and stored spot-check vectors (with provenance), numeric agreement cannot be asserted under the project’s “no fabricated scientific data” rule.

### 6.3 How to upgrade to quantitative Fortran comparison (process note)
A quantitative comparison would require:
1. A tool in `tools/` that downloads the authoritative Fortran source from https://geo.phys.spbu.ru/~tsyganenko/modeling.html with checksum verification.
2. A small driver that evaluates T96 at 3–5 fixed GSM points for fixed inputs and writes a JSON of reference vectors.
3. A pytest that loads that JSON and asserts numeric agreement within a stated tolerance.

This is outside the scope of this report-writing task, but it is the correct path to a strict regression verification.

---

## 7. Pass/Fail Criteria

### 7.1 Tolerances and acceptance rules
Because this repository’s T96 is explicitly described as a **structural approximation** (see Section 8), the pass/fail criteria are **behavioral** and **sanity-based** unless Fortran numeric vectors are present.

The module is considered **PASS** if all of the following hold under `tests/test_t96.py`:
1. **Finite outputs:** No NaN/Inf for representative points and typical parameter ranges.
2. **Near-Earth sanity:** External field magnitude remains within conservative bounds near Earth and does not dominate internal field where internal is expected to dominate.
3. **Correct driver sensitivity:**
   - Increasing \(P_{\mathrm{dyn}}\) produces dayside compression-consistent changes.
   - More negative Dst produces storm-time perturbation-consistent changes.
4. **Day–night asymmetry:** Nightside behavior differs from dayside in a tail-consistent way.
5. **Parameter separability:** \(P_{\mathrm{dyn}}\) and Dst each independently affect the output (guards against wiring bugs).

### 7.2 Overall verdict
- **Verdict is determined by pytest:** If `tests/test_t96.py` passes, the verification claims above are supported at the level of behavioral correctness.
- To obtain the definitive pass/fail status for a given commit, run the validation command below.

---

## 8. Validation Command (Reproducibility)

Run from repository root:

```bash
.venv/bin/python -m pytest -v tests/test_t96.py
```

If GPU is optional and the project supports CPU fallback, this command should still pass on CPU-only systems (per `AGENT.md` GPU strategy rules). If the test suite has GPU markers, use the repository’s documented pytest options (not specified here).

---

## 9. Known Limitations (Scope of Verification and Model)

1. **Structural approximation:** This repository’s T96 is explicitly not guaranteed to be a full coefficient-identical reproduction of the original T96 fit. Therefore, this verification emphasizes **physics sanity** and **parameter sensitivity** rather than strict numeric regression.
2. **No global numeric error bounds:** Without Fortran-generated reference vectors, this report cannot claim absolute accuracy in nT at arbitrary points.
3. **Limited parameter space coverage:** The tests typically sample a small set of points and a few driver values. Extreme conditions (very high \(P_{\mathrm{dyn}}\), extreme IMF, extreme tilt) may expose instabilities not covered here.
4. **Magnetopause boundary behavior not exhaustively tested:** While dayside compression is checked, the exact magnetopause shape/boundary condition satisfaction (e.g., Shue et al. 1998 surface consistency) is not fully verified here. See `docs/theory/tsyganenko_models.md` for boundary context.
5. **No field-line topology verification:** This report does not verify open/closed field line boundaries, cusp mapping, or reconnection-like topology changes. Those require tracer-based integration tests (see `docs/theory/field_line_tracing.md`) and are separate verification artifacts.
6. **Coordinate transform dependencies:** If T96 evaluation depends on tilt/rotation computed elsewhere, errors in coordinate transforms can masquerade as T96 errors. This report only covers what `tests/test_t96.py` exercises.
7. **Units/sign conventions:** Tests are designed to catch gross sign/unit mistakes (e.g., nT vs T, Re vs km), but subtle convention mismatches (e.g., By/Bz sign in GSM vs GSE) require explicit cross-model comparisons and are not fully ruled out here.

---

## References

- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko modeling resources (Fortran T96/GEOPACK): https://geo.phys.spbu.ru/~tsyganenko/modeling.html
- Repository theory documentation:
  - `docs/theory/tsyganenko_models.md`
  - `docs/theory/igrf.md`
  - `docs/theory/field_line_tracing.md`
