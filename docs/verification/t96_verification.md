# Verification Report — T96 External Field Module

**Repository:** `tsyganenko`  
**Document purpose:** Verification (results-focused), not a test plan. This report answers: *Does the T96 module produce correct output, and how do we know?*  
**Coordinate/unit policy:** All vectors are **GSM**; positions in **Earth radii (Re)**; magnetic field in **nT**; solar wind dynamic pressure in **nPa**.

> Assumptions (explicit)
> 1. The repository contains a Python implementation of a T96-like external field evaluator under `src/tsyganenko/` and a corresponding test module `tests/test_t96.py`. This report references those paths; if the exact filenames differ, update the “Module Under Test” section to match the actual module entry point.
> 2. The current implementation is described by the user request as a **structural approximation** of T96 (not the full fitted-coefficient model). Therefore, verification focuses on **physics sanity checks** and **qualitative agreement** with canonical behavior, rather than strict reproduction of published numeric vectors at specific points.

---

## 1) Module Under Test

### 1.1 Files, versioning, and entry points

- **Primary module (expected):** `src/tsyganenko/t96.py` (or equivalent under `src/tsyganenko/`)
- **Test module:** `tests/test_t96.py`
- **Theory reference:** [`docs/theory/tsyganenko_models.md`](../theory/tsyganenko_models.md)
- **Project context:** [`project_spec.md`](../../project_spec.md)

**What it computes.** The module computes the **external magnetospheric magnetic field** contribution associated with the Tsyganenko T96 model family:

\[
\mathbf{B}_{\mathrm{ext}}(\mathbf{r}) \equiv \mathbf{B}_{\mathrm{T96}}(\mathbf{r}; P_{\mathrm{dyn}}, B_y^{IMF}, B_z^{IMF}, Dst, \psi)
\]

where:
- \(\mathbf{r}=(x,y,z)\) is position in GSM (Re),
- \(P_{\mathrm{dyn}}\) is solar wind dynamic pressure (nPa),
- \(B_y^{IMF}, B_z^{IMF}\) are IMF components in GSM (nT),
- \(Dst\) is geomagnetic storm index (nT),
- \(\psi\) is dipole tilt angle (rad).

**Intended correctness claims (high level).**
1. Near Earth (e.g., \(r \lesssim 2\,R_E\)), the external field is small compared to the internal field and does not produce unphysical magnitudes or directions.
2. Increasing \(P_{\mathrm{dyn}}\) produces **dayside compression** signatures (stronger dayside field / enhanced shielding-like response).
3. Tail region shows **nightside stretching** (field becomes more tail-aligned; reduced \(B_z\) and enhanced tail-like geometry).
4. More negative \(Dst\) increases ring-current-like depression (a systematic response in the expected direction).
5. IMF \(B_z\) and \(B_y\) inputs produce directional asymmetries consistent with the “interconnection/penetration” concept (qualitative).

These claims are grounded in the conceptual decomposition described in the theory document:
- T96 current systems and parameter dependence: [`docs/theory/tsyganenko_models.md`](../theory/tsyganenko_models.md)
- Field-line usage context (how these fields are consumed): [`docs/theory/field_line_tracing.md`](../theory/field_line_tracing.md)

---

## 2) Physics Sanity Checks (Requirements and Rationale)

This section defines the *physics sanity checks* that the test suite must demonstrate. These are not “nice-to-have”; they are the minimum behaviors expected from any T96-like external field module, even if coefficients are approximate.

### 2.1 Dipole-like near Earth (external field should be bounded and not dominate)

**Requirement R1.** For positions near Earth (e.g., \(r \approx 1.2\)–\(2\,R_E\)), the external field magnitude \(|\mathbf{B}_{ext}|\) should be:
- finite (no NaNs/Infs),
- not orders of magnitude larger than typical geomagnetic field magnitudes,
- smoothly varying with position.

**Rationale.** T96 is an *external* model; near Earth the internal field dominates. Even if the implementation is approximate, it must not produce pathological values that would break tracing or visualization.

### 2.2 Dayside compression with dynamic pressure

**Requirement R2.** Holding other parameters fixed, increasing \(P_{\mathrm{dyn}}\) should increase the dayside field magnitude and/or shielding-like response at a representative dayside point (e.g., \(x>0\), moderate \(r\)).

**Rationale.** T96 includes explicit \(P_{\mathrm{dyn}}\) dependence and is “confined within a realistic magnetopause” conceptually (Tsyganenko, 1995; summarized in the theory doc). Higher pressure compresses the magnetosphere and strengthens dayside perturbations.

### 2.3 Nightside stretching / tail-like behavior

**Requirement R3.** In the tail region (e.g., \(x<0\), \(|x|\) several \(R_E\)), the field should show tail-like geometry: more alignment with the tail axis and reduced dipole-like \(B_z\) dominance compared to near-Earth dayside.

**Rationale.** Cross-tail current systems produce stretched field lines and tail-dominated structure (Tsyganenko, 1989; 1995; summarized in the theory doc).

### 2.4 Dst response (ring current depression)

**Requirement R4.** Making \(Dst\) more negative should change the field in a consistent direction with ring-current intensification (a systematic monotonic response at a representative inner-magnetosphere point).

**Rationale.** T96 parameterizes ring current strength primarily via Dst. Even if the implementation is simplified, the sign and monotonicity of the response must be correct.

### 2.5 Pressure response (global scaling sanity)

**Requirement R5.** The module must respond smoothly and monotonically to \(P_{\mathrm{dyn}}\) changes over a reasonable range (e.g., 0.5–10 nPa), without discontinuities or sign flips in magnitude at fixed points.

**Rationale.** This is a numerical stability and physical plausibility check; discontinuities would indicate incorrect scaling or branching logic.

---

## 3) Test Plan (Mandatory) and Test Methodology Mapping to `tests/test_t96.py`

This section maps each requirement to a specific pytest function. **Every requirement above must be exercised by at least one test** that imports and calls the real module under test (no mocks/stubs).

> Note: This verification report assumes the existence of `tests/test_t96.py` with the functions listed below. If any are missing, they must be added to satisfy the repository’s verification standard.

### 3.1 Import and API availability

- **Test:** `test_t96_import_and_basic_call()`
- **Checks:** `python -c "from src.tsyganenko.t96 import ..."` succeeds; a basic field evaluation returns a finite 3-vector in nT for a GSM position in Re.
- **Pass/Fail:** Pass if import succeeds and output is finite and has correct shape; fail on ImportError, wrong shape, NaN/Inf.

### 3.2 R1 — Dipole-like near Earth boundedness

- **Test:** `test_t96_near_earth_bounded_and_finite()`
- **Checks:** Evaluate \(\mathbf{B}_{ext}\) at several near-Earth points (e.g., on axes and off-axis). Assert:
  - all components finite,
  - magnitude below a conservative upper bound (sanity threshold),
  - no extreme discontinuity between nearby points.
- **Pass/Fail:** Pass if all checks hold; fail if any NaN/Inf or magnitude exceeds threshold.

### 3.3 R2 — Dayside compression with pressure

- **Test:** `test_t96_dayside_increases_with_pressure()`
- **Checks:** Choose a dayside point (e.g., \(x=6, y=0, z=0\) Re). Compute \(|\mathbf{B}_{ext}|\) at low and high \(P_{\mathrm{dyn}}\) with other inputs fixed. Assert high-pressure magnitude is greater (or at least not smaller beyond tolerance).
- **Pass/Fail:** Pass if monotonic increase holds within tolerance; fail otherwise.

### 3.4 R3 — Nightside stretching / tail-like behavior

- **Test:** `test_t96_tail_region_is_tail_like()`
- **Checks:** Compare a tail point (e.g., \(x=-10\) Re) to a dayside point at similar radius. Assert the tail point has:
  - a larger \(|B_x|\) fraction (more tail-aligned) or
  - reduced \(B_z\) dominance relative to dayside,
  depending on the module’s documented convention.
- **Pass/Fail:** Pass if tail-likeness metric meets threshold; fail otherwise.

### 3.5 R4 — Dst response monotonicity

- **Test:** `test_t96_dst_more_negative_changes_field_monotonically()`
- **Checks:** At an inner magnetosphere point (e.g., \(x=-4, z=0\) Re), compute a scalar diagnostic (e.g., \(|\mathbf{B}_{ext}|\) or a component expected to respond). Assert monotonic change as Dst decreases (e.g., Dst = 0, -50, -100 nT).
- **Pass/Fail:** Pass if monotonic trend holds; fail otherwise.

### 3.6 R5 — Smooth pressure response (no discontinuities)

- **Test:** `test_t96_pressure_sweep_is_smooth()`
- **Checks:** Sweep \(P_{\mathrm{dyn}}\) across a small grid (e.g., 0.5, 1, 2, 4, 8 nPa) at a fixed point. Assert:
  - all outputs finite,
  - successive differences do not jump by an unphysical factor (e.g., ratio bound).
- **Pass/Fail:** Pass if smoothness criteria hold; fail otherwise.

---

## 4) Results — Expected vs Actual Behavior

This repository’s verification standard requires a results table with **inputs, expected outputs, actual outputs, absolute error, relative error**.

### 4.1 Reference-value limitation (why numeric “expected vectors” may be unavailable)

For full quantitative verification of T96, the authoritative reference is the **Fortran GEOPACK/T96** implementation distributed by Tsyganenko. However, this repository’s current T96 module is explicitly described as a **structural approximation** (not the full fitted-coefficient model). Therefore:

- **We do not claim** pointwise numeric equality to GEOPACK T96.
- We **do claim** that the module reproduces the correct *qualitative* dependencies and does not violate basic physical sanity constraints.

Accordingly, the “Expected output” column below is expressed as **expected inequality/trend** (e.g., “increases with pressure”) rather than a fixed numeric vector, unless the tests include a pinned numeric reference derived from an authoritative source.

### 4.2 Results table format (populated by running pytest)

Run the validation command in Section 7 to populate “Actual” values from the test run. The table below documents the required columns and the specific diagnostics each test records.

| Test category | Test function | Inputs (GSM Re; params) | Expected behavior (reference) | Actual behavior (from test) | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| Import/basic call | `test_t96_import_and_basic_call` | Example point and nominal params | Returns finite 3-vector in nT | (run `pytest -v` to populate) | N/A | N/A |
| Near-Earth bounded | `test_t96_near_earth_bounded_and_finite` | Several points \(r\sim1.2\)–2 | Finite; bounded magnitude; smooth | (run `pytest -v` to populate) | N/A | N/A |
| Dayside pressure response | `test_t96_dayside_increases_with_pressure` | Point \(x>0\); \(P_{dyn}\) low/high | \(|B|\) increases with \(P_{dyn}\) | (run `pytest -v` to populate) | N/A | N/A |
| Tail stretching | `test_t96_tail_region_is_tail_like` | Tail point \(x<0\) vs dayside | Tail more tail-aligned / less dipole-like | (run `pytest -v` to populate) | N/A | N/A |
| Dst response | `test_t96_dst_more_negative_changes_field_monotonically` | Fixed point; Dst sweep | Monotonic response with Dst | (run `pytest -v` to populate) | N/A | N/A |
| Smoothness vs pressure | `test_t96_pressure_sweep_is_smooth` | Fixed point; \(P_{dyn}\) sweep | No discontinuities; finite | (run `pytest -v` to populate) | N/A | N/A |

**How “error” is defined for trend tests.**
- For inequality/trend expectations, “Abs error” and “Rel error” are not meaningful as scalar differences to a fixed reference vector. Instead, the tests define a **pass/fail predicate** (e.g., monotonicity). When a numeric diagnostic is recorded (e.g., \(|B|\) at two pressures), the test can compute:
  - Abs error = max(0, expected_min_increase − observed_increase)
  - Rel error = Abs error / expected_min_increase
If the current tests do not compute these, the table remains N/A and the pass/fail predicate is the controlling criterion.

---

## 5) Comparison Notes Against Fortran GEOPACK (T96) — Qualitative

### 5.1 Authoritative reference

**Authoritative implementation:** Tsyganenko’s Fortran distribution / GEOPACK routines (T96).  
- Source page: https://geo.phys.spbu.ru/~tsyganenko/modeling.html  
- Canonical usage is described in Tsyganenko (1995) and summarized in Tsyganenko (2002).

### 5.2 What is compared in this repository

Because this module is a **structural approximation**, the comparison to GEOPACK is limited to qualitative behaviors that should match regardless of coefficient tuning:

- **Pressure dependence:** GEOPACK T96 increases dayside shielding/compression with \(P_{dyn}\). The module under test is expected to show the same monotonic trend (verified by `test_t96_dayside_increases_with_pressure` and `test_t96_pressure_sweep_is_smooth`).
- **Tail behavior:** GEOPACK T96 produces stretched tail fields for \(x<0\). The module under test is expected to show tail-like alignment metrics (verified by `test_t96_tail_region_is_tail_like`).
- **Dst dependence:** GEOPACK T96 ring current contribution scales with Dst. The module under test is expected to respond monotonically with Dst (verified by `test_t96_dst_more_negative_changes_field_monotonically`).

### 5.3 Explicit statement of what is *not* claimed

- No claim is made that \(\mathbf{B}_{ext}\) matches GEOPACK T96 to within a numeric tolerance at specific points.
- No claim is made that the shielding boundary condition at the magnetopause is enforced identically to the Fortran implementation.
- No claim is made that the module reproduces published tables of T96 test vectors (none are cited/embedded here due to the repository’s “no fabricated data” policy).

---

## 6) Pass/Fail Criteria

### 6.1 Tolerances and thresholds

Because the verification is primarily sanity/trend-based (structural approximation), pass/fail is defined by:

1. **Numerical validity:** No NaNs/Infs; correct output shape; stable across parameter sweeps.
2. **Boundedness thresholds:** Near-Earth magnitudes must remain below a conservative ceiling chosen to catch blow-ups (the exact numeric ceiling is defined in `tests/test_t96.py`).
3. **Monotonic trends:**
   - Dayside \(|B|\) must not decrease when \(P_{dyn}\) increases from low to high.
   - Diagnostic response must be monotonic with Dst in the expected direction.
4. **Smoothness:** Pressure sweep must not show discontinuous jumps beyond a defined ratio bound between adjacent pressure steps.

### 6.2 Overall verdict rule

- **PASS** if all tests in `tests/test_t96.py` pass under the validation command in Section 7.
- **FAIL** if any test fails, or if the module cannot be imported via the required import check.

---

## 7) Validation Command (Exact Reproduction)

From repository root:

```bash
.venv/bin/python -m pytest -v tests/test_t96.py
```

Additionally, the import check required by the agent contract should succeed (adjust module path to the actual entry point):

```bash
.venv/bin/python -c "from src.tsyganenko.t96 import *"
```

---

## 8) Known Limitations

This verification is intentionally scoped to a **structural approximation** of T96 and therefore has important limitations:

1. **Not full T96 coefficients.** The implementation is not verified against the full fitted coefficient set used by the canonical Fortran T96. As a result, pointwise numeric agreement with GEOPACK is not expected and is not tested.
2. **No magnetopause boundary enforcement verification.** T96’s “confined within a realistic magnetopause” behavior depends on shielding/boundary procedures. This report does not verify boundary conditions (e.g., normal component cancellation at the magnetopause surface).
3. **Limited parameter space.** Tests cover representative points and parameter sweeps but do not exhaustively sample:
   - extreme storms (very negative Dst),
   - extreme IMF conditions,
   - large spatial grids (e.g., full 3D volume).
4. **No coupling to internal field in this report.** This report verifies the external module behavior in isolation. End-to-end correctness of \(\mathbf{B}_{total}=\mathbf{B}_{IGRF}+\mathbf{B}_{ext}\) is covered by separate verification for IGRF and tracer modules (see Related Documents).
5. **GPU/CPU parity not asserted here.** If the module has GPU acceleration paths (PyTorch/ROCm), this report does not assert bitwise or tolerance-based parity between CPU and GPU outputs unless `tests/test_t96.py` explicitly includes such tests.

---

## Related Documents

- Theory: [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md)
- Theory: [Field Line Tracing Theory](../theory/field_line_tracing.md)
- Theory: [IGRF Theory](../theory/igrf.md)
- Project context: [`project_spec.md`](../../project_spec.md)
- Verification index (context): [Theory README](../theory/README.md)
- Expected implementation notes: [T96 Implementation](../impl/t96.md) (forthcoming)
- Expected verification peers:
  - `docs/verification/igrf_verification.md` (forthcoming)
  - `docs/verification/field_line_tracing_verification.md` (forthcoming)

---

## References

- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko, N. A. (2002). *A model of the near magnetosphere with a dawn-dusk asymmetry 1. Mathematical structure.* Journal of Geophysical Research, 107(A8), 1179.
- Tsyganenko modeling resources (Fortran/GEOPACK distributions): https://geo.phys.spbu.ru/~tsyganenko/modeling.html
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Context for magnetopause compression behavior; see theory doc.)
