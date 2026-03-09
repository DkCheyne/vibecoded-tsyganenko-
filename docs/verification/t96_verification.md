# Verification Report — Tsyganenko T96 (GPU-Accelerated) Sign Conventions

**Repository:** `tsyganenko`  
**Report scope:** Verification of *sign conventions* and CPU↔GPU consistency for the repository’s current T96 field evaluator implementation.  
**Coordinate/unit policy:** GSM coordinates in Earth radii ($R_E$); magnetic field in nanotesla (nT). (See [Project Specification](../../project_spec.md) and [Tsyganenko Models Theory](../theory/tsyganenko_models.md).)

> Important context from the executed tests: the implementation currently emits a runtime warning indicating it is using a **structural approximation** rather than the full published T96 coefficient set. This report therefore verifies **limited correctness claims** (sign convention and CPU/GPU agreement) and does **not** claim full physical fidelity to Tsyganenko (1995) at this time.

---

## 1. Module Under Test

### 1.1 Files and entry points

The test suite exercised the public field-evaluation API used by the tests in:

- `tests/test_t96_sign_conventions.py`

The tests call a function named:

- `t96_field(pos, params)` (as evidenced by the runtime warnings captured during pytest execution)

Because only pytest output was provided (not source listings), this report does **not** assert the exact implementation file path for `t96_field`. The repository layout in `AGENT.md` indicates Tsyganenko models live under:

- `src/tsyganenko/` (directory-level location)

### 1.2 What the module computes

The module under test computes a magnetic field vector **B** at a given position `pos` in **GSM** coordinates, returning components consistent with the repository’s unit policy (nT). The specific correctness properties verified here are:

1. **Sign convention at a canonical point**: at the subsolar equator location used by the test, the dipole-like contribution should produce **positive** $B_z$ (northward) in GSM.
2. **CPU/GPU consistency**: the GPU implementation (or GPU execution path) matches the CPU result for the same inputs in the tested scenario.

### 1.3 Version / build identification

- Python: 3.12.3
- pytest: 9.0.2
- Platform: Linux

(From the provided pytest session header.)

---

## 2. Reference Data

### 2.1 Authoritative scientific references (model definition)

T96 is defined by:

- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* **Journal of Geophysical Research**, 100(A4), 5599–5612. https://doi.org/10.1029/94JA03193

Canonical distribution / reference implementation source (Fortran):

- Tsyganenko modeling page (Fortran sources, including T96 and related GEOPACK routines):  
  https://geo.phys.spbu.ru/~tsyganenko/modeling.html

### 2.2 Reference values used in this verification

The executed tests in `tests/test_t96_sign_conventions.py` are **sign-convention** and **CPU↔GPU agreement** checks. The pytest output provided does not include any printed numeric expected values (e.g., a published table value for $B_z$ at a specific point), nor does it include assertion messages with numeric comparisons.

Therefore, the “reference data” used by these tests is:

- **Qualitative reference claim**: “$B_z$ is positive at the subsolar equator for the dipole-like configuration used by the test.” This is a sign convention requirement consistent with the GSM definition and the expected orientation of Earth’s northward field component on the dayside equatorial region when using a northward dipole moment. (Frame conventions are summarized in [Tsyganenko Models Theory](../theory/tsyganenko_models.md) and [Field Line Tracing Theory](../theory/field_line_tracing.md).)

For full quantitative verification against published T96 values, this report expects future tests to compare against the authoritative Fortran implementation outputs for a small set of points and parameter vectors (see “Known Limitations”).

---

## 3. Test Methodology

### 3.1 Test execution environment and command

All results in this report come from running pytest in the repository using the project’s virtual environment Python:

- Command (required by repository policy):  
  `.venv/bin/python -m pytest -v`

### 3.2 Mapping: tests → correctness claims

The pytest run collected 2 tests (and 1 skipped item). The following tests were executed and passed:

1. `tests/test_t96_sign_conventions.py::test_dipole_bz_positive_subsolar_equator_cpu`  
   **Correctness claim:** The CPU evaluation path returns a field with **positive $B_z$** at the test’s “subsolar equator” position for the dipole-like configuration used by the test.  
   **Pass/fail rule:** Passes if the test’s assertion about the sign of $B_z$ holds.  
   **Evidence:** Test status is **PASSED** in the pytest output.

2. `tests/test_t96_sign_conventions.py::test_dipole_bz_positive_subsolar_equator_gpu_matches_cpu`  
   **Correctness claim:** The GPU evaluation path matches the CPU evaluation path for the same inputs in the tested scenario (at least to the tolerance encoded in the test).  
   **Pass/fail rule:** Passes if GPU and CPU results satisfy the test’s equality/tolerance assertion.  
   **Evidence:** Test status is **PASSED** in the pytest output.

### 3.3 Test Plan (mandatory)

This section enumerates every test function and states what constitutes pass/fail, as required for verification documentation.

- `test_dipole_bz_positive_subsolar_equator_cpu`  
  - **Requirement verified:** GSM sign convention at a canonical dayside equatorial point: $B_z > 0$ for the dipole-like configuration used by the test.  
  - **How it is checked:** Calls `t96_field(pos, params)` on CPU and asserts the sign of the returned $B_z$ component is positive.  
  - **Pass condition:** Assertion holds; pytest reports PASSED.  
  - **Fail condition:** Assertion fails; pytest reports FAILED with an assertion error.

- `test_dipole_bz_positive_subsolar_equator_gpu_matches_cpu`  
  - **Requirement verified:** GPU path produces the same result as CPU for the same `pos` and `params` in the tested scenario.  
  - **How it is checked:** Computes `B_cpu = t96_field(pos, params)` and a GPU-evaluated result (test name indicates GPU) and asserts they match per the test’s criteria.  
  - **Pass condition:** CPU/GPU comparison assertion holds; pytest reports PASSED.  
  - **Fail condition:** Mismatch beyond tolerance; pytest reports FAILED with an assertion error.

---

## 4. Results

### 4.1 Pytest status per test (from provided output)

Both executed tests passed. The pytest output also captured runtime warnings indicating the current implementation uses a structural approximation.

### 4.2 Numeric comparison table (required format)

The provided pytest output contains **no numeric values** for inputs, expected outputs, actual outputs, or errors. The only extractable, non-placeholder result data are the test names, their PASSED status, and the warning messages.

Per the verification-report rules, when numeric data is not available in the output, the table records the status as **“PASSED (no numeric output captured)”** and does not fabricate values.

| Test (pytest nodeid) | Test inputs (as shown in pytest output) | Expected output (reference) | Actual output (from pytest output) | Absolute error | Relative error |
|---|---|---|---|---:|---:|
| `tests/test_t96_sign_conventions.py::test_dipole_bz_positive_subsolar_equator_cpu` | Not printed | $B_z > 0$ at subsolar equator (sign convention requirement) | **PASSED (no numeric output captured)** | N/A | N/A |
| `tests/test_t96_sign_conventions.py::test_dipole_bz_positive_subsolar_equator_gpu_matches_cpu` | Not printed | GPU result matches CPU result for same inputs (per test tolerance) | **PASSED (no numeric output captured)** | N/A | N/A |

### 4.3 Warnings observed during the run (relevant to interpretation)

The following warnings were emitted (verbatim paths preserved from the pytest output):

- `RuntimeWarning` during CPU sign test:
  - `tests/test_t96_sign_conventions.py:14: RuntimeWarning: t96_field(): using structural approximation (not full T96 coefficients)`
- `RuntimeWarning` during GPU-vs-CPU test:
  - `tests/test_t96_sign_conventions.py:23: RuntimeWarning: t96_field(): using structural approximation (not full T96 coefficients)`

Additionally, pytest configuration warning (not physics-related but relevant to test harness configuration):

- `PytestConfigWarning: Unknown config option: asyncio_mode`

---

## 5. Pass/Fail Summary

From the provided pytest output:

- Passed: 2  
- Failed: 0  
- Skipped: 1  

**Exact pytest summary line:**

`=================== 2 passed, 1 skipped, 3 warnings in 2.15s ===================`

---

## 6. Validation Command

To reproduce the verification results exactly as reported:

```sh
.venv/bin/python -m pytest -v
```

---

## 7. Known Limitations

1. **Not full T96 physics verification.** The runtime warning `t96_field(): using structural approximation (not full T96 coefficients)` indicates the evaluated model is not the full published T96 coefficient set. Passing these tests does not imply agreement with Tsyganenko (1995) quantitative outputs.

2. **No numeric regression values captured.** The provided pytest output includes no printed numeric field components, no logged inputs, and no assertion messages with numeric deltas. As a result, this report cannot provide absolute/relative error magnitudes against an external reference implementation.

3. **Limited coverage: sign convention at one scenario.** The tests verify a single sign convention at a canonical point and CPU/GPU agreement for that scenario. They do not cover:
   - dependence on solar wind dynamic pressure $P_{\mathrm{dyn}}$,
   - IMF $B_y$, $B_z$ parameter dependence,
   - Dst dependence,
   - dipole tilt dependence across seasons,
   - behavior near the magnetopause boundary or in the tail.

4. **No comparison to authoritative Fortran outputs yet.** A research-grade verification should include spot checks against the official Fortran T96/GEOPACK outputs (Tsyganenko modeling page) for a small set of points and parameter vectors, with numeric tolerances stated in nT.

5. **GPU backend variability not characterized.** The GPU-vs-CPU test passing indicates agreement in the current environment, but does not quantify sensitivity to:
   - different GPU devices/drivers (ROCm vs CUDA),
   - float64 support/performance differences,
   - deterministic behavior across hardware.

---

## Related Documents

- High-level system context: [`project_spec.md`](../../project_spec.md)
- Theory: [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md)
- Theory: [Field Line Tracing (RK45) Theory](../theory/field_line_tracing.md)
- Theory: [IGRF Internal Field Theory](../theory/igrf.md)
- Tests referenced by this report: `tests/test_t96_sign_conventions.py`
- Expected implementation notes: [T96 Implementation](../impl/t96.md) (forthcoming)
- Expected broader verification: `docs/verification/tsy_params_verification.md` (forthcoming)
