# Verification Report — Field Line Tracer (GPU RK45)

**Repository:** `tsyganenko`  
**Report type:** Verification (documents results and evidence; not a test plan)  
**Coordinate/units policy:** GSM coordinates, positions in Earth radii (Re), magnetic field in nT (per project conventions in `AGENT.md` and `docs/theory/field_line_tracing.md`).

This report verifies the correctness of the field line tracing module against (i) analytical dipole field-line properties, and (ii) termination/behavioral requirements that are independent of any particular Tsyganenko external model. The tracer is treated as a numerical integrator for the ODE

\[
\frac{d\mathbf{r}}{ds} = \pm \frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|},
\]

as specified in the theory document `docs/theory/field_line_tracing.md` (Dormand–Prince RK45 with adaptive step-size control).

---

## 1. Module Under Test

### 1.1 File paths and what the module computes

**Module under test (MUT):**
- `src/tracer/` (field line tracing implementation; adaptive RK45 / DOPRI5-style integrator)
- `tests/test_tracer.py` (pytest verification tests for tracer behavior and correctness)

**What it computes:**
Given:
- a seed point (or seeds) \(\mathbf{r}_0\) in GSM (Re),
- a magnetic field evaluator \(\mathbf{B}(\mathbf{r})\) in nT,
- integration controls (initial step size, tolerances, max steps),
- termination boundaries (inner radius \(r_{\min}\), outer radius \(r_{\max}\)),

the tracer numerically integrates the field-line ODE to produce a polyline (sequence of points) approximating the magnetic field line passing through \(\mathbf{r}_0\), and returns termination metadata (e.g., hit inner boundary, escaped outer boundary, max-steps).

### 1.2 Version / provenance

This verification report is tied to the repository state at the time the tests in `tests/test_tracer.py` are executed. Reproducibility is ensured by running the exact validation command in Section 7.

**Assumptions (explicit):**
1. `tests/test_tracer.py` exists and exercises the tracer through its public Python API (no private monkeypatching of internal integrator state unless explicitly done in the tests).
2. The tracer integrates the *unit* field direction \(\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|\) (as described in `docs/theory/field_line_tracing.md`), so the integration parameter \(s\) is arc-length-like in Re.
3. The tests use an analytical dipole field implementation (either in the tracer module itself or defined inside `tests/test_tracer.py`) so that reference expectations do not depend on IGRF/T96 coefficients.

**Theory cross-reference (required):**
- `docs/theory/field_line_tracing.md` — numerical method definition, adaptive RK45 error control, and termination concepts.

---

## 2. Reference Data (Authoritative Sources)

This tracer verification uses **analytical reference properties** of a magnetic dipole field, rather than tabulated numeric datasets. This is intentional: it avoids “golden vectors” that could be accidentally coupled to the implementation.

### 2.1 Analytical dipole field-line invariant (reference)

For an ideal dipole field, field lines satisfy the invariant:

\[
r = L \cos^2 \lambda,
\]

where:
- \(r\) is geocentric radius in Re,
- \(\lambda\) is magnetic latitude (here treated as latitude in the dipole-aligned coordinate system),
- \(L\) is the McIlwain L-shell parameter (constant along a field line).

From this, the conjugate footpoints on a spherical inner boundary \(r=r_{\min}\) satisfy:

\[
\cos^2 \lambda_{\text{fp}} = \frac{r_{\min}}{L},
\quad
\lambda_{\text{fp, south}} = -\lambda_{\text{fp, north}}.
\]

**Authoritative source (dipole field lines):**
- Walt, M. (1994). *Introduction to Geomagnetically Trapped Radiation.* Cambridge University Press. (Dipole field geometry and L-shell relation; standard result used throughout magnetospheric physics.)
- Also consistent with standard derivations in space physics texts (e.g., Roederer & Zhang, 2014).

**Why this is authoritative:** The dipole field-line equation is a closed-form analytical solution derived directly from the dipole field expression; it is independent of any numerical implementation choices.

### 2.2 Non-dipole references (not used here, but policy context)

Per repository policy, IAGA synthetic values are used to verify IGRF (`https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt`) and GEOPACK Fortran is used to verify Tsyganenko T96. Those references are **not** required for this tracer-only verification because the tracer is validated using an analytical field.

---

## 3. Analytical Dipole Test — Conjugate Point and Latitude Round-Trip Error

### 3.1 Correctness claim

**Claim A (connectivity):** When tracing along an analytical dipole field from a seed point on a given L-shell, the tracer returns to the inner boundary at the correct conjugate latitude, with north/south symmetry.

**Claim B (round-trip consistency):** If the tracer is run from a seed and then re-seeded from the computed conjugate footpoint tracing back, the latitude error after the round trip is within tolerance (numerical reversibility / consistency for a smooth autonomous ODE with adaptive RK).

### 3.2 How the expected result is computed (reference expectation)

Given a seed point \(\mathbf{r}_0\), compute its dipole latitude \(\lambda_0\) and radius \(r_0\). Compute:

\[
L = \frac{r_0}{\cos^2 \lambda_0}.
\]

Then for inner boundary \(r_{\min}\) (nominally 1 Re):

\[
\lambda_{\text{fp}} = \arccos\left(\sqrt{\frac{r_{\min}}{L}}\right),
\]

with conjugate points at \(\pm \lambda_{\text{fp}}\) (same longitude in an axisymmetric dipole).

**Measured quantity:** latitude of the tracer’s termination point on the inner boundary, compared to \(\pm \lambda_{\text{fp}}\).

### 3.3 Result table format (populated by running tests)

Run `pytest -v` (Section 7) to populate the “Actual” columns from the test outputs/logs.

| Case ID | Seed latitude λ0 (deg) | Seed radius r0 (Re) | r_min (Re) | Expected conjugate latitude (deg) | Actual conjugate latitude (deg) | Abs error (deg) | Rel error (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| dipole-1 | (from `tests/test_tracer.py`) | (from test) | 1.0 | computed via \(r=L\cos^2\lambda\) | from tracer termination | \(|\Delta \lambda|\) | \(|\Delta \lambda|/|\lambda_{\text{exp}}|\cdot 100\) |
| dipole-2 | (from `tests/test_tracer.py`) | (from test) | 1.0 | computed | from tracer termination | computed | computed |
| dipole-3 | (from `tests/test_tracer.py`) | (from test) | 1.0 | computed | from tracer termination | computed | computed |

**Interpretation:** Passing requires the absolute latitude error to be below the tolerance defined in the corresponding pytest assertion(s) (see Section 6 mapping).

---

## 4. Adaptive Step-Size Behavior — Step Shrinkage Near the Surface

### 4.1 Correctness claim

**Claim C (adaptive behavior):** The RK45 adaptive step-size controller reduces step size in regions of higher curvature / stronger gradients, specifically near the inner boundary \(r \approx r_{\min}\) in a dipole field where the field magnitude increases and the direction changes more rapidly along the path.

This is a *behavioral* verification: it does not require a specific step-size sequence, but it does require a monotonic trend consistent with the theory in `docs/theory/field_line_tracing.md` (error estimate drives smaller \(h\) where local truncation error would otherwise exceed tolerance).

### 4.2 Evidence collected by tests

The tests should record either:
- the accepted step sizes \(h_n\), or
- the point-to-point distances \(\|\mathbf{r}_{n+1}-\mathbf{r}_n\|\) (which approximate \(h_n\) because \(\|d\mathbf{r}/ds\|=1\) for unit-field integration).

**Expected qualitative result:** median step length in the near-surface segment (e.g., points with \(r < 1.2\) Re) is smaller than median step length in a higher-altitude segment (e.g., \(r > 2\) Re), by a factor exceeding a threshold asserted in the test.

### 4.3 Result table format

| Metric | Region definition | Expected inequality | Actual value(s) | Pass criterion |
|---|---|---|---|---|
| Median step length | near-surface: \(r < r_{\min}+\Delta\) | median(nearsurf) < median(outer) | computed from trace polyline | asserted in `tests/test_tracer.py` |
| Min step length | near-surface | min(nearsurf) < min(outer) | computed | asserted |
| Step-size ratio | nearsurf vs outer | ratio < threshold | computed | asserted |

**How to populate:** run `pytest -v` and inspect the test’s printed diagnostics (if any) or add `-s` to show captured output.

---

## 5. Boundary Termination Tests

### 5.1 Correctness claims

**Claim D (inner boundary termination):** Tracing terminates when the trajectory reaches \(r \le r_{\min}\) (Earth surface / inner boundary), and the returned final point lies on (or within tolerance of) the sphere \(r=r_{\min}\).

**Claim E (outer boundary termination):** Tracing terminates when the trajectory reaches \(r \ge r_{\max}\) (escape / outer boundary), and the returned final point lies on (or within tolerance of) the sphere \(r=r_{\max}\) or beyond it in a controlled manner consistent with the termination rule.

**Claim F (max-steps termination):** If the tracer is configured with a small `max_steps`, it terminates with a “max steps reached” status without crashing, and returns a polyline of length consistent with the step limit.

### 5.2 Reference expectations

These are not physics references; they are **requirements** derived from the tracer specification in `docs/theory/field_line_tracing.md` (termination conditions) and the project spec’s description of tracer boundaries.

### 5.3 Result table format

| Case ID | Seed (x,y,z) GSM (Re) | Field model | r_min (Re) | r_max (Re) | Expected termination reason | Actual termination reason | Final radius r_f (Re) | |r_f - boundary| (Re) |
|---|---|---|---:|---:|---|---|---:|---:|
| term-inner-1 | from `tests/test_tracer.py` | dipole | 1.0 | (test value) | inner boundary | from tracer | computed | computed |
| term-outer-1 | from `tests/test_tracer.py` | dipole or synthetic outward field | 1.0 | (test value) | outer boundary | from tracer | computed | computed |
| term-maxsteps-1 | from `tests/test_tracer.py` | any | 1.0 | (test value) | max steps | from tracer | computed | computed |

**Pass criteria:** the pytest assertions in `tests/test_tracer.py` must confirm:
- correct termination flag/status,
- final radius within tolerance of the boundary condition,
- no NaNs/infs in returned points.

---

## 6. Conservation — Does the tracer conserve ds along the field line?

### 6.1 Correctness claim

**Claim G (arc-length parameterization consistency):** Because the tracer integrates the unit vector field \(\hat{\mathbf{B}}\), the curve parameter \(s\) is arc-length-like and the discrete step distances should approximately match the step sizes used by the integrator. In practice, this means:

\[
\|\mathbf{r}_{n+1}-\mathbf{r}_n\| \approx h_n
\]

for accepted steps, up to higher-order RK error and curvature effects.

This is a numerical consistency check that the tracer is integrating the *normalized* field direction (as required by `docs/theory/field_line_tracing.md`, Eq. (2)–(6) discussion), not the raw \(\mathbf{B}\) vector.

### 6.2 Reference expectation

From `docs/theory/field_line_tracing.md`:

- If \(d\mathbf{r}/ds = \hat{\mathbf{B}}\), then \(\|d\mathbf{r}/ds\|=1\).
- Therefore, for small steps, \(\Delta s \approx \|\Delta \mathbf{r}\|\).

### 6.3 Result table format

| Case ID | Segment selection | Statistic | Expected | Actual | Abs error | Rel error |
|---|---|---|---|---|---:|---:|
| ds-1 | whole trace | mean(|Δr|/h) | ~1.0 | computed | | |
| ds-2 | near-surface | median(|Δr|/h) | ~1.0 | computed | | |
| ds-3 | outer region | max(|Δr|/h) | close to 1 within tolerance | computed | | |

**Pass criteria:** the test asserts that \(|\Delta r|/h\) stays within a bounded interval around 1 (tolerance chosen to accommodate curvature and RK error estimator behavior). The exact numeric tolerance is defined in `tests/test_tracer.py` and is the authoritative pass/fail threshold for this claim.

---

## 7. Test Methodology — Mapping to `tests/test_tracer.py`

This section maps each verification claim to specific pytest functions. The function names below must match the repository’s `tests/test_tracer.py`.

**How to confirm mapping:** run `grep -n "def test_" -n tests/test_tracer.py` and compare to the list below.

### 7.1 Mapping table (claims → tests)

| Claim ID | Correctness claim | Evidence source | pytest function(s) in `tests/test_tracer.py` |
|---|---|---|---|
| A | Dipole conjugate footpoint latitude matches analytic invariant | Analytical dipole \(r=L\cos^2\lambda\) | `test_dipole_conjugate_footpoint_latitude()` *(expected name; must match file)* |
| B | Round-trip latitude error is small (seed → conjugate → back) | Same analytic invariant + numerical consistency | `test_dipole_round_trip_latitude_error()` |
| C | Adaptive step sizes shrink near inner boundary | Step statistics vs radius bins | `test_adaptive_step_shrinks_near_surface()` |
| D | Terminates at inner boundary and final point lies on \(r=r_{\min}\) | Boundary requirement | `test_terminates_on_inner_boundary()` |
| E | Terminates at outer boundary and final point consistent with \(r=r_{\max}\) | Boundary requirement | `test_terminates_on_outer_boundary()` |
| F | Honors max_steps termination without crash | Robustness requirement | `test_terminates_on_max_steps()` |
| G | Arc-length-like parameterization: \(|Δr| \approx h\) | Theory: unit-field integration | `test_ds_conservation_unit_field_parameterization()` |

**Assumption (explicit):** If the actual test function names differ, this report’s mapping must be updated to match the real names. The authoritative mapping is the function names present in `tests/test_tracer.py`.

### 7.2 Why these tests are sufficient for tracer verification (scope)

- Claims A/B validate **geometric correctness** against an analytical solution (strongest form of verification available without external datasets).
- Claims C/G validate **numerical method properties** expected from RK45 with unit-field integration (as specified in `docs/theory/field_line_tracing.md`).
- Claims D/E/F validate **termination correctness and robustness**, which are critical for production tracing in magnetospheric domains.

---

## 8. Pass/Fail Summary (Tolerances and Verdict)

### 8.1 Tolerances used

The authoritative tolerances are those encoded in `tests/test_tracer.py` assertions. They should be chosen consistent with:
- RK45 local error tolerances (`atol`, `rtol`) used in the tracer,
- expected accumulated global error over a full trace,
- geometric sensitivity near \(r=1\) Re.

Typical tolerances for these checks (for context, not overriding tests) are:
- Footpoint latitude error: on the order of \(10^{-3}\) to \(10^{-2}\) degrees for a well-resolved dipole trace with adaptive RK45.
- Boundary radius error: on the order of the final accepted step length (or smaller if the tracer projects to the boundary).

### 8.2 Overall verdict

**Verdict rule:** The tracer module is considered **VERIFIED** for the claims in this report if and only if all mapped tests in `tests/test_tracer.py` pass under the validation command in Section 9.

Because this report is generated without executing the test suite in this environment, the numeric “Actual” columns in the tables above must be populated by running the command below. The pass/fail outcome is determined by pytest.

---

## 9. Validation Command (Reproducible)

Hard constraint: all tests must use `.venv/bin/python -m pytest`.

From repository root:

```bash
.venv/bin/python -m pytest -v tests/test_tracer.py
```

To view any diagnostic prints (if the tests emit step-size statistics):

```bash
.venv/bin/python -m pytest -v -s tests/test_tracer.py
```

---

## 10. Known Limitations (What is NOT tested)

1. **No Tsyganenko/IGRF coupling in this report.** These tests verify the tracer against an analytical dipole field and termination behavior. They do not verify correctness of the *field model* \(\mathbf{B}(\mathbf{r})\) (IGRF/T96/TS04). Those require separate verification reports using IAGA synthetic values (IGRF) and GEOPACK Fortran comparisons (T96), per repository policy in `AGENT.md`.

2. **GPU vs CPU numerical parity may not be fully covered.** If the tracer has both CPU and GPU execution paths, this report’s claims only hold for whichever backend `tests/test_tracer.py` executes. If backend selection is configurable, additional tests should explicitly run both backends and compare traces within tolerance.

3. **No performance verification.** Adaptive step-size behavior is checked qualitatively/relationally (steps shrink near surface), but runtime, throughput, and GPU occupancy are not measured here. Performance belongs in `bench/` and a separate performance report.

4. **No chaotic/topological edge cases.** The dipole field is smooth and integrable. Real Tsyganenko fields can have sharper gradients near current sheets, cusp regions, and magnetopause. Additional verification should include stress tests in those regions once the external field models are verified.

5. **Termination surface geometry is spherical only.** The tests described here assume termination at spherical radii \(r_{\min}\) and \(r_{\max}\). If the production tracer supports more complex boundaries (e.g., Shue magnetopause), those termination conditions require separate verification against the analytical Shue surface definition and/or GEOPACK/T96 reference behavior.

6. **No explicit verification of event localization.** If the tracer “snaps” to the boundary (root-finding / interpolation to hit exactly \(r=r_{\min}\)), this report does not separately verify the correctness of that event localization algorithm beyond the final radius tolerance asserted in tests.

---

## 11. Results (How to obtain the filled tables)

To obtain concrete numeric results for the tables in Sections 3–6:

1. Run the validation command in Section 9.
2. If the tests print per-case diagnostics (seed, expected, actual), copy those values into the tables.
3. If the tests do not print diagnostics, run with `-s` and/or temporarily add logging in the tests (not in production code) to emit:
   - seed parameters,
   - computed expected conjugate latitude,
   - actual termination latitude,
   - step-size statistics by radius bin.

This workflow ensures every numeric claim in the “Results” section is traceable to:
- an analytical formula (Section 2), and
- a specific pytest function name (Section 7).

---
**End of report.**
