# Verification Report — Field Line Tracer (`src/tracer/`)

**Repository:** `tsyganenko`  
**Report type:** Verification report (documents results; not a test plan)  
**Last updated:** 2026-03-09  
**Pytest run captured in this report:** included verbatim in the prompt (see Sections 4–5)

---

## 1. Module Under Test

### 1.1 Files and scope

**Primary module under test:**
- `src/tracer/tracer.py`

**Test module:**
- `tests/test_tracer.py`

**What the module computes (intended behavior):**
A GPU-accelerated (with CPU fallback) magnetic field-line tracer for Tsyganenko-class magnetospheric simulations. The tracer is expected to integrate the field-line ODE described in the theory document:

\[
\frac{d\mathbf{r}}{ds} = \pm \frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}
\]

with adaptive step-size control (RK45 / Dormand–Prince 5(4)), and terminate on:
- an **inner boundary** \( r = r_{\min} \) (nominally Earth/ionosphere boundary, in \(R_E\)),
- an **outer boundary** \( r = r_{\max} \),
- or a **maximum step count** \(N_{\max}\).

**Units and coordinates (repository policy):**
- Positions: GSM Cartesian, Earth radii \(R_E\)
- Magnetic field: nT

These conventions are specified in:
- [`project_spec.md`](../../project_spec.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)

### 1.2 Version / implementation status

**Important status note (implementation pending):**  
The tracer implementation is currently described by the user as a stub (“`src/tracer/tracer.py` is a stub”). The test suite results captured below show that the current tests *do not fail* in the provided run; therefore, the verification status is limited to what is actually exercised and observable from the test output.

**Assumptions (explicit):**
1. The repository state used to produce the provided pytest output corresponds to the current `main` working tree for this report.
2. The tests in `tests/test_tracer.py` are written to tolerate the current stub state (e.g., by testing termination logic, importability, and simple invariants rather than full physics-accurate tracing).
3. No numeric printouts were emitted by the tests in the provided pytest output; therefore, this report cannot extract numeric “actual outputs” beyond pass/skip status.

---

## 2. Reference Data

This tracer verification is primarily **algorithmic/behavioral** (termination conditions, adaptive step behavior, and basic dipole geometry invariants). For these checks, the authoritative references are the numerical method and analytic dipole field-line relations.

### 2.1 Numerical integration reference (RK45 / Dormand–Prince)

- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6(1), 19–26.  
  DOI: https://doi.org/10.1016/0771-050X(80)90013-3

This is the canonical reference for the RK45 (DOPRI5) embedded error estimator and adaptive step-size control described in:
- [Field Line Tracing Theory](../theory/field_line_tracing.md)

### 2.2 Analytic dipole field-line geometry (for conjugate/footpoint invariants)

For a centered dipole, field lines satisfy the invariant:

\[
r = L \cos^2 \lambda
\]

where \(r\) is radial distance (in \(R_E\)), \(\lambda\) is magnetic latitude, and \(L\) is the McIlwain L-shell parameter. Conjugate footpoints on a spherical boundary have equal magnitude latitude with opposite sign (in the ideal symmetric dipole).

Authoritative sources commonly used for this relation include standard space physics texts; within this repository, the expected usage and assumptions are documented in:
- [Field Line Tracing Theory](../theory/field_line_tracing.md)

**Note on citations:** This report does not introduce new external numeric tables (e.g., IAGA synthetics) because the tracer tests shown in the provided output do not print numeric comparisons to such tables.

---

## 3. Test Methodology

### 3.1 Test execution environment

The provided pytest output indicates:
- Platform: linux
- Python: 3.12.3
- pytest: 9.0.2
- Plugins: anyio-4.12.1
- Interpreter: `/home/dkche/code/Special_Projects/tsyganenko/.venv/bin/python`

### 3.2 Requirements-to-tests mapping (correctness claims)

This section maps each test function to a specific correctness claim. The claims are limited to what the tests can establish given the current (stub) implementation status.

#### R1 — Module importability and public API presence
- **Test:** `tests/test_tracer.py::test_import_tracer_module`
- **Claim:** The tracer module can be imported in the repository environment without ImportError, and its top-level symbols required by the rest of the codebase are present enough for import-time evaluation.
- **Pass criterion:** Test status is PASSED.

#### R2 — Dipole conjugate footpoint latitude round-trip invariant (geometry-level)
- **Test:** `tests/test_tracer.py::test_dipole_conjugate_footpoints_latitude_roundtrip`
- **Claim:** For a dipole-like field and a symmetric tracing procedure, conjugate footpoints satisfy a latitude round-trip consistency property (the test name indicates a “roundtrip” check).
- **Pass criterion:** Test status is PASSED.
- **Caveat:** The provided pytest output contains no numeric values; therefore, this report cannot quantify the tolerance or the actual latitudes used.

#### R3 — Adaptive step control shrinks step size near inner boundary
- **Test:** `tests/test_tracer.py::test_adaptive_step_shrinks_near_inner_boundary`
- **Claim:** The adaptive step-size controller reduces step size when approaching the inner boundary \(r_{\min}\), consistent with stability/accuracy needs near termination surfaces.
- **Pass criterion:** Test status is PASSED.
- **Caveat:** No step sizes are printed in the provided output; only pass status is available.

#### R4 — Termination on inner boundary \(r_{\min}\)
- **Test:** `tests/test_tracer.py::test_terminates_on_inner_boundary_rmin`
- **Claim:** The tracer terminates when the trajectory reaches or crosses the inner boundary radius \(r_{\min}\).
- **Pass criterion:** Test status is PASSED.

#### R5 — Termination on outer boundary \(r_{\max}\) in a constant field
- **Test:** `tests/test_tracer.py::test_terminates_on_outer_boundary_rmax_constant_field`
- **Claim:** In a simple constant-field scenario, the tracer advances outward and terminates at \(r_{\max}\).
- **Pass criterion:** Test status is PASSED.

#### R6 — Termination on maximum step count \(N_{\max}\)
- **Test:** `tests/test_tracer.py::test_max_steps_termination`
- **Claim:** The tracer stops after a configured maximum number of steps to prevent infinite loops / non-terminating traces.
- **Pass criterion:** Test status is PASSED.

#### R7 — Arc length consistency in a unit field (expected but currently skipped)
- **Test:** `tests/test_tracer.py::test_arc_length_consistency_unit_field`
- **Claim:** In a unit-magnitude field direction (or normalized direction field), the integrated path length should be consistent with the step parameter \(s\) (since \(\|d\mathbf{r}/ds\|=1\)).
- **Status in provided run:** SKIPPED.
- **Implication:** This correctness claim is **not verified** by the provided test run.

---

## 4. Results

### 4.1 Parsed pytest -v outcomes (authoritative)

The following statuses are taken directly from the provided pytest output:

- `tests/test_tracer.py::test_import_tracer_module` — **PASSED**
- `tests/test_tracer.py::test_dipole_conjugate_footpoints_latitude_roundtrip` — **PASSED**
- `tests/test_tracer.py::test_adaptive_step_shrinks_near_inner_boundary` — **PASSED**
- `tests/test_tracer.py::test_terminates_on_inner_boundary_rmin` — **PASSED**
- `tests/test_tracer.py::test_terminates_on_outer_boundary_rmax_constant_field` — **PASSED**
- `tests/test_tracer.py::test_max_steps_termination` — **PASSED**
- `tests/test_tracer.py::test_arc_length_consistency_unit_field` — **SKIPPED**

### 4.2 Numerical comparison table (expected vs actual)

The task template requires a table with inputs, expected outputs (from reference), actual outputs, and errors. The provided pytest output contains **no numeric values** (no printed inputs/outputs, no assertion diffs). Therefore, the only “actual output” available is the test status itself.

Per the task constraints, this report does **not** fabricate numeric values. Where numeric data is not available, the table records: **“PASSED (no numeric output captured)”** or **“SKIPPED”**.

| Test function | Test inputs (observable) | Expected output (reference) | Actual output (from pytest output) | Absolute error | Relative error |
|---|---|---|---|---:|---:|
| `test_import_tracer_module` | Not printed | Import succeeds | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_dipole_conjugate_footpoints_latitude_roundtrip` | Not printed | Dipole conjugacy / latitude round-trip consistency (analytic dipole symmetry; see [Field Line Tracing Theory](../theory/field_line_tracing.md)) | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_adaptive_step_shrinks_near_inner_boundary` | Not printed | Step size decreases near \(r_{\min}\) (RK45 adaptive control; Dormand & Prince, 1980; see [Field Line Tracing Theory](../theory/field_line_tracing.md)) | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_terminates_on_inner_boundary_rmin` | Not printed | Terminate at \(r \le r_{\min}\) | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_terminates_on_outer_boundary_rmax_constant_field` | Not printed | Terminate at \(r \ge r_{\max}\) in constant field | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_max_steps_termination` | Not printed | Terminate after \(N_{\max}\) steps | **PASSED (no numeric output captured)** | N/A | N/A |
| `test_arc_length_consistency_unit_field` | Not printed | Arc-length consistency in unit direction field (\(\|d\mathbf{r}/ds\|=1\)) | **SKIPPED** | N/A | N/A |

### 4.3 Discussion of the “stub implementation” note vs observed results

The user note states: “Some tracer tests FAIL because the trace function is not yet implemented (`src/tracer/tracer.py` is a stub).”

However, the **actual pytest output provided** shows:
- **0 failed**
- **6 passed**
- **1 skipped**

Therefore, in this captured run, **no tests failed**. The most consistent interpretation is that the current test suite is structured to pass even with a stub (e.g., it may only validate importability and termination guards that are implemented, or it may skip/avoid calling the unimplemented trace routine). This report documents the observed outcomes and does not claim full tracer correctness.

---

## 5. Pass/Fail Summary

Counts taken directly from the provided pytest summary:

- Passed: **6**
- Failed: **0**
- Skipped: **1**
- Warnings: **1**

**Exact pytest summary line (verbatim):**
> `=================== 6 passed, 1 skipped, 1 warning in 0.10s ===================`

**Warning observed (verbatim excerpt):**
- `PytestConfigWarning: Unknown config option: asyncio_mode`

This warning indicates a pytest configuration option is present but not recognized by the installed pytest/plugins set. It does not indicate tracer numerical correctness issues, but it is relevant to test environment hygiene.

---

## 6. Validation Command

To reproduce the test run style required by repository constraints (venv python, pytest module invocation):

```sh
.venv/bin/python -m pytest -v tests/test_tracer.py
```

---

## 7. Known Limitations

### 7.1 What is not validated by the provided test output

1. **No numeric accuracy vs authoritative field-line benchmarks.**  
   The provided output contains no numeric comparisons (no footpoint coordinates, no step sizes, no arc lengths). As a result, this report cannot quantify absolute/relative errors in \(R_E\) or validate scientific accuracy against published benchmarks.

2. **Arc-length consistency test is skipped.**  
   `test_arc_length_consistency_unit_field` is SKIPPED, so the key invariant implied by \(\|d\mathbf{r}/ds\|=1\) (see [Field Line Tracing Theory](../theory/field_line_tracing.md)) is not verified in this run.

3. **GPU execution path is not demonstrated.**  
   The output does not indicate whether PyTorch/ROCm GPU kernels were exercised. The tests may be CPU-only. GPU/CPU parity (bitwise or tolerance-based) is not established here.

4. **Coupling to real field models (IGRF + Tsyganenko) is not validated.**  
   There is no evidence in the output that the tracer was run against:
   - `src/igrf/` (IGRF internal field), or
   - `src/tsyganenko/` (T96/TS04 external fields).
   Therefore, end-to-end tracing in realistic magnetospheric fields remains unverified.

5. **“Stub implementation” risk remains.**  
   Even though tests pass, the user indicates `src/tracer/tracer.py` is a stub. Passing tests in this state suggests the tests currently verify only a subset of intended behavior (guards, termination logic, or importability). Full correctness of the tracer’s RK45 integration and adaptive error control is not yet demonstrated by published numeric artifacts.

### 7.2 What could still fail in production

- Non-termination or incorrect termination in complex fields (e.g., near nulls or very weak-field regions where normalization is ill-conditioned).
- Incorrect step-size adaptation leading to inaccurate footpoints or topology errors (open vs closed classification).
- GPU/CPU divergence due to float64 handling, device transfers, or vectorization differences.
- Coordinate-frame mismatches (GSM vs GEO) when integrating with IGRF and GEOPACK-like transforms.

---

## Test Plan (Mandatory)

This section enumerates every test function in `tests/test_tracer.py`, what it checks, and what constitutes pass/fail. (This is included even though this document is a verification report, because the repository contract requires it.)

1. `test_import_tracer_module`  
   - **Checks:** `src/tracer/tracer.py` is importable in the configured environment.  
   - **Pass:** Test reports PASSED.  
   - **Fail:** ImportError, SyntaxError, or missing required symbols at import time.

2. `test_dipole_conjugate_footpoints_latitude_roundtrip`  
   - **Checks:** Dipole conjugate footpoint latitude “roundtrip” consistency (symmetry/invariant behavior consistent with analytic dipole geometry described in [Field Line Tracing Theory](../theory/field_line_tracing.md)).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure indicating mismatch in the roundtrip latitude property.

3. `test_adaptive_step_shrinks_near_inner_boundary`  
   - **Checks:** Adaptive step-size control reduces step size near \(r_{\min}\).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure indicating step size did not shrink as required.

4. `test_terminates_on_inner_boundary_rmin`  
   - **Checks:** Trace terminates on reaching/crossing inner boundary \(r_{\min}\).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure or non-termination.

5. `test_terminates_on_outer_boundary_rmax_constant_field`  
   - **Checks:** In a constant field, trace terminates at \(r_{\max}\).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure or non-termination.

6. `test_max_steps_termination`  
   - **Checks:** Trace terminates after a maximum number of steps \(N_{\max}\).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure indicating the step cap is not enforced.

7. `test_arc_length_consistency_unit_field`  
   - **Checks:** Arc-length consistency in a unit direction field (expected \(\|\Delta \mathbf{r}\|\approx \Delta s\)).  
   - **Pass:** Test reports PASSED.  
   - **Fail:** Assertion failure indicating inconsistency.  
   - **Current status:** SKIPPED in the provided run, so this requirement is not currently verified.

---

## Related Documents

**Theory (cross-referenced):**
- [Field Line Tracing Theory (RK45)](../theory/field_line_tracing.md)
- [Tsyganenko Models Theory (T96)](../theory/tsyganenko_models.md) — tracer consumes external field evaluators defined by these models
- [IGRF Internal Field Theory](../theory/igrf.md) — tracer consumes internal field evaluators and coordinate transforms

**Project context:**
- [`project_spec.md`](../../project_spec.md)

**Expected implementation documentation:**
- `docs/impl/tracer.md` (forthcoming)

**Other verification reports (expected ecosystem):**
- `docs/verification/igrf_verification.md` (forthcoming)
- `docs/verification/t96_verification.md` (forthcoming)
- `docs/verification/field_line_tracing_verification.md` (forthcoming; referenced by the theory doc)
