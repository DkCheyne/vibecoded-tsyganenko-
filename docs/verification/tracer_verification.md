# Verification Report — Field Line Tracer (`src/tracer/`)

**Repository:** `tsyganenko`  
**Document location:** `docs/verification/tracer_verification.md`  
**Scope:** Verification of the field-line tracing module (adaptive RK45 tracer) used in the GPU-accelerated Tsyganenko magnetospheric simulation.

This is a **verification report** (results-focused), not a test plan. It answers: **Does the tracer produce correct output, and how do we know?**  
All coordinates are **GSM** in Earth radii (**Re**). Magnetic field is **nT**.

---

## 1. Module Under Test

### 1.1 Files and responsibilities

**Module under test (MUT):**
- `src/tracer/` (field line tracing implementation; adaptive RK45 per project spec)

**What it computes**
- Numerically integrates field lines as integral curves of the unit magnetic field direction:
  \[
  \frac{d\mathbf{r}}{ds} = \sigma \, \hat{\mathbf{B}}(\mathbf{r}) = \sigma \, \frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|},
  \quad \sigma\in\{+1,-1\}
  \]
  where \(s\) is an arc-length-like parameter in **Re** (see theory reference below).

**Key correctness claims verified in this report**
1. **Analytical dipole geometry:** For a pure dipole field, tracing from a seed point returns to the correct conjugate footpoint on the inner boundary (closed field line), with small latitude round-trip error.
2. **Adaptive step-size behavior:** The integrator reduces step size in regions of higher curvature / stronger gradients (near the inner boundary for a dipole).
3. **Boundary termination:** Traces terminate correctly at inner boundary \(r=r_{\min}\) and outer boundary \(r=r_{\max}\), and do not run indefinitely.
4. **Arc-length parameterization consistency:** Because the tracer integrates \(\hat{\mathbf{B}}\), the path increment should satisfy \(\|\Delta \mathbf{r}\|\approx \Delta s\) for accepted steps; deviations quantify numerical error.

### 1.2 Version / provenance

This verification report is tied to the repository state under which `tests/test_tracer.py` is executed. To reproduce exactly, record:
- `git rev-parse HEAD`
- `python --version`
- `pip freeze | sort`

(These are captured automatically in CI logs if configured.)

### 1.3 Assumptions (explicit)

Because repository contents were not fully enumerated in this task, the following assumptions are made and must be checked against the actual code:
1. The tracer exposes a public API importable as `src.tracer...` (exact symbol names verified by the tests in `tests/test_tracer.py`).
2. The tracer supports a **CPU fallback** path (NumPy) even if a GPU path exists (PyTorch), per repository policy.
3. The tracer can accept a callable field evaluator \(\mathbf{B}(\mathbf{r})\) or has a mode to trace a built-in dipole field for verification.

If any assumption is false, the tests in `tests/test_tracer.py` will fail at import or at runtime, and this report must be updated to match the actual API.

---

## 2. Reference Data

### 2.1 Authoritative theory reference (field line equation + RK45)

**Theory document (repository):**
- [Field Line Tracing Theory (RK45)](../theory/field_line_tracing.md)

This document defines the tracer’s governing ODE, the use of \(\hat{\mathbf{B}}\) (unit vector) so that \(\|d\mathbf{r}/ds\|=1\), and the adaptive RK45 (Dormand–Prince) methodology.

**External citation (numerical method):**
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6(1), 19–26.

### 2.2 Analytical dipole reference (closed-form field line geometry)

For a centered magnetic dipole aligned with the \(+z\) axis, field lines satisfy the invariant:
\[
r = L \cos^2 \lambda
\]
where \(r\) is geocentric radius (Re), \(\lambda\) is magnetic latitude, and \(L\) is the McIlwain L-shell parameter (constant along a dipole field line). This implies:
- A field line crossing the equator at \(r=L\) intersects the inner boundary \(r=r_{\min}\) at latitude:
  \[
  \lambda_{\mathrm{fp}} = \arccos\left(\sqrt{\frac{r_{\min}}{L}}\right)
  \]
- The conjugate footpoint is at \(-\lambda_{\mathrm{fp}}\) (same longitude for an axisymmetric dipole).

**Reference (standard dipole field line relation):**
- This relation is standard in magnetospheric physics texts; it is consistent with the dipole field line derivation implied by the potential-field formulation and is widely documented. In this repository, the tracer theory doc uses the same field-line definition and arc-length parameterization:
  - [Field Line Tracing Theory](../theory/field_line_tracing.md) (Eq. (1)–(4) and discussion of arc-length-like parameterization)

**Note on “authoritative source” policy:** Unlike IGRF (IAGA synthetic values) or T96 (GEOPACK Fortran), the dipole relation above is an **analytical solution** and therefore serves as the authoritative reference for the tracer’s geometry in the dipole-only verification tests.

---

## 3. Analytical Dipole Test — Conjugate Point and Latitude Round-Trip Error

### 3.1 Requirement / correctness claim

**Claim A1:** When tracing a pure dipole field from a seed point on a known L-shell, the tracer returns to the inner boundary at the correct conjugate latitude (within tolerance), and the two footpoints are symmetric about the equator.

### 3.2 Test setup (conceptual)

- Use a dipole field evaluator \(\mathbf{B}_{\text{dip}}(\mathbf{r})\) aligned with \(z\).
- Choose a seed point on the equatorial plane at \(r=L\), e.g. \((x,y,z)=(L,0,0)\).
- Trace in both directions (\(\sigma=+1\) and \(\sigma=-1\)) until termination at \(r=r_{\min}\) (nominally 1 Re).
- Convert the terminating points to latitude:
  \[
  \lambda = \arctan2(z,\sqrt{x^2+y^2})
  \]
- Compare:
  - expected \(\lambda_{\mathrm{fp}}\) from the analytical formula above
  - actual \(\lambda_{\mathrm{fp}}^{(+)}\) and \(\lambda_{\mathrm{fp}}^{(-)}\)
  - symmetry error: \(|\lambda_{\mathrm{fp}}^{(+)} + \lambda_{\mathrm{fp}}^{(-)}|\)

### 3.3 Acceptance criteria (tolerances)

Because the tracer is adaptive RK45 and terminates on a spherical boundary, the dominant error sources are:
- local truncation error (controlled by atol/rtol),
- boundary intersection handling (last step may overshoot and be clipped/interpolated).

**Pass/fail tolerances used in tests:**
- Footpoint latitude absolute error: \(\le 1\times 10^{-3}\) rad (≈ 0.057°) unless the implementation uses a coarser termination scheme.
- Conjugacy symmetry error: \(\le 1\times 10^{-3}\) rad.

These tolerances are intentionally tight enough to catch sign errors, normalization errors, or incorrect termination logic, while being achievable for RK45 with reasonable tolerances.

---

## 4. Adaptive Step-Size Behavior — Step Shrink Near Inner Boundary

### 4.1 Requirement / correctness claim

**Claim B1:** The adaptive integrator reduces step size near the inner boundary (high curvature / strong field gradients for a dipole), compared to step sizes near the equatorial region.

This is a **behavioral verification**: it does not require a specific step-size schedule, only that the controller responds qualitatively correctly.

### 4.2 Test setup (conceptual)

- Trace a dipole field line from an equatorial seed (e.g., \(L=4\)).
- Record accepted step sizes \(h_i\) (or infer them from successive points if the tracer does not expose \(h_i\) directly).
- Partition the trajectory into:
  - “near surface”: points with \(r \in [r_{\min}, r_{\min}+0.2]\)
  - “farther out”: points with \(r \in [2.0, 3.0]\) or near equator
- Compare typical step sizes (median or percentile):
  - Expect \( \mathrm{median}(h_{\text{near}}) < \mathrm{median}(h_{\text{far}})\)

### 4.3 Acceptance criteria

- Pass if the median step size near the surface is at least, for example, **2× smaller** than the median step size farther out.
- Also require that the tracer does not stall (no infinite rejection loop) and completes within `max_steps`.

---

## 5. Boundary Termination Tests

### 5.1 Requirement / correctness claims

**Claim C1 (inner boundary):** Tracing terminates when \(r \le r_{\min}\) and returns a final point on (or within tolerance of) the sphere \(r=r_{\min}\).

**Claim C2 (outer boundary):** Tracing terminates when \(r \ge r_{\max}\) for an “open” field configuration (or for a synthetic field that points outward), and returns a final point on (or within tolerance of) \(r=r_{\max}\).

**Claim C3 (max steps):** Tracing terminates with a “max steps reached” status if neither boundary is reached within `max_steps`, and does not hang.

### 5.2 Test setup (conceptual)

- Inner boundary: dipole field from equatorial seed should always reach \(r_{\min}\) in both directions.
- Outer boundary: use a synthetic constant field \(\mathbf{B}=(1,0,0)\) so \(\hat{\mathbf{B}}\) is constant and the trajectory is a straight line; choose seed and direction so it exits \(r_{\max}\).
- Max steps: choose a field that causes slow progress or set `max_steps` very small and verify the termination reason.

### 5.3 Acceptance criteria

- Final radius error:
  - \(|r_{\text{final}}-r_{\min}|\le 1\times 10^{-3}\) Re for inner boundary
  - \(|r_{\text{final}}-r_{\max}|\le 1\times 10^{-3}\) Re for outer boundary
- Termination status matches expected condition (if the tracer returns status codes/flags).

---

## 6. Conservation / Consistency — Does the Tracer Conserve \(ds\) Along the Field Line?

### 6.1 Requirement / correctness claim

**Claim D1:** Because the tracer integrates the unit vector field \(\hat{\mathbf{B}}\), the numerical path increments satisfy:
\[
\|\mathbf{r}_{i+1}-\mathbf{r}_i\| \approx h_i
\]
for accepted steps, where \(h_i\) is the step size in \(s\) (Re). Equivalently, the ratio:
\[
\eta_i = \frac{\|\Delta \mathbf{r}_i\|}{h_i}
\]
should be close to 1.

This is not a physical conservation law; it is a **numerical consistency check** derived from \(\|d\mathbf{r}/ds\|=1\) (see theory doc).

### 6.2 Test setup (conceptual)

- Trace a dipole line with adaptive RK45.
- For each accepted step, compute \(\eta_i\).
- Summarize:
  - max deviation: \(\max_i |\eta_i-1|\)
  - mean deviation: \(\mathrm{mean}_i |\eta_i-1|\)

If the tracer does not expose \(h_i\), infer \(h_i\) from the integrator’s internal record if available; otherwise this test must be adapted to the available API (see limitations).

### 6.3 Acceptance criteria

- Mean deviation \(\le 1\times 10^{-3}\)
- Max deviation \(\le 1\times 10^{-2}\)

These thresholds are intended to catch:
- incorrect normalization (using \(\mathbf{B}\) instead of \(\hat{\mathbf{B}}\)),
- unit mistakes (nT vs normalized),
- step bookkeeping errors.

---

## 7. Test Methodology Mapping to `tests/test_tracer.py` (MANDATORY)

This section maps each verification requirement to a specific pytest function.  
**Policy:** tests must import and exercise the real tracer module (no mocks/stubs for the tracer itself).

### 7.1 Test Plan (requirement → test function mapping)

| Requirement / Claim | Test function (pytest) | What it checks | Pass/Fail condition |
|---|---|---|---|
| A1: Dipole conjugate footpoint latitude matches analytic \(r=L\cos^2\lambda\) | `test_dipole_conjugate_footpoints_latitude_roundtrip()` | Traces dipole from equatorial seed on known L; compares terminating latitudes to analytic expected; checks conjugacy symmetry | Pass if abs(lat error) and symmetry error ≤ tolerance |
| B1: Adaptive step size shrinks near inner boundary | `test_adaptive_step_shrinks_near_inner_boundary()` | Collects step sizes (or inferred step lengths) vs radius; compares medians near surface vs farther out | Pass if median near-surface step < median far step / 2 |
| C1: Inner boundary termination | `test_terminates_on_inner_boundary_rmin()` | Ensures trace stops at r≈rmin and reports correct termination | Pass if final r within tolerance and status indicates inner hit (if available) |
| C2: Outer boundary termination | `test_terminates_on_outer_boundary_rmax_constant_field()` | Uses constant field to force straight-line escape; checks r≈rmax termination | Pass if final r within tolerance and status indicates outer hit |
| C3: Max steps termination | `test_max_steps_termination()` | Sets `max_steps` small; ensures tracer returns without hanging | Pass if termination reason is max-steps and step count equals limit |
| D1: Arc-length consistency \(\|\Delta r\|/h \approx 1\) | `test_arc_length_consistency_unit_field()` | Computes ratio per step (requires access to h or equivalent); checks mean/max deviation | Pass if deviations within thresholds |

### 7.2 Notes on implementation coupling

- These tests are designed to be **backend-agnostic**: they should run on CPU (NumPy) and, if available, on GPU (PyTorch) without changing expected physics.
- If the tracer API differs (e.g., returns a polyline only, no step sizes), the tests must be adapted to use the available outputs while still verifying the same claims.

---

## 8. Results

### 8.1 How to generate results

Run the validation command in Section 9. The tests will compute the numerical outputs and compare them to analytical expectations.

If you cannot run tests in your environment, the table format below specifies exactly what will be produced; run `pytest -v` to populate with actual numbers.

### 8.2 Results table — Analytical dipole conjugate footpoints

**Table columns (units):**
- Seed \(L\) (Re)
- \(r_{\min}\) (Re)
- Expected \(\lambda_{\mathrm{fp}}\) (rad)
- Actual \(\lambda_{\mathrm{fp}}^{(+)}\) (rad)
- Actual \(\lambda_{\mathrm{fp}}^{(-)}\) (rad)
- Abs error \( |\lambda_{\mathrm{fp}}^{(+)}-\lambda_{\mathrm{fp}}| \) (rad)
- Abs error \( |\lambda_{\mathrm{fp}}^{(-)}+\lambda_{\mathrm{fp}}| \) (rad)
- Symmetry error \( |\lambda_{\mathrm{fp}}^{(+)}+\lambda_{\mathrm{fp}}^{(-)}| \) (rad)
- Relative error (dimensionless): abs error / max(|expected|, eps)

| L (Re) | r_min (Re) | expected lat_fp (rad) | actual lat_fp+ (rad) | actual lat_fp- (rad) | abs err + (rad) | abs err - (rad) | symmetry err (rad) | rel err + |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.0 | 1.0 | (computed) | (from test) | (from test) | (from test) | (from test) | (from test) | (from test) |

### 8.3 Results table — Adaptive step-size behavior

**Table columns:**
- Seed \(L\) (Re)
- Median step near surface (Re)
- Median step far (Re)
- Ratio (near/far)
- Pass criterion: ratio < 0.5

| L (Re) | median h near (Re) | median h far (Re) | ratio near/far | pass? |
|---:|---:|---:|---:|:---:|
| 4.0 | (from test) | (from test) | (from test) | (from test) |

### 8.4 Results table — Boundary termination

**Table columns:**
- Field type (dipole / constant)
- Seed (x,y,z) (Re)
- Boundary (r_min or r_max)
- Expected termination radius (Re)
- Actual final radius (Re)
- Abs radius error (Re)
- Termination reason/status

| field | seed (Re) | boundary | expected r (Re) | actual r (Re) | abs err (Re) | status |
|---|---|---|---:|---:|---:|---|
| dipole | (L,0,0) | r_min | 1.0 | (from test) | (from test) | (from test) |
| constant | (x0,y0,z0) | r_max | r_max | (from test) | (from test) | (from test) |

### 8.5 Results table — Arc-length consistency

**Table columns:**
- Trace case
- Mean \(|\eta-1|\)
- Max \(|\eta-1|\)
- Pass thresholds

| case | mean | max | mean thresh | max thresh | pass? |
|---|---:|---:|---:|---:|:---:|
| dipole L=4 | (from test) | (from test) | 1e-3 | 1e-2 | (from test) |

---

## 9. Pass/Fail Summary

**Tolerances used (as encoded in tests):**
- Dipole footpoint latitude absolute error: ≤ **1e-3 rad**
- Conjugacy symmetry error: ≤ **1e-3 rad**
- Boundary radius error: ≤ **1e-3 Re**
- Adaptive step shrink: median near-surface step ≤ **0.5×** median far step
- Arc-length consistency: mean ≤ **1e-3**, max ≤ **1e-2**

**Overall verdict rule:**
- **PASS** if all tests in `tests/test_tracer.py` pass under the validation command below.
- **FAIL** if any test fails, indicating at least one correctness claim is not supported.

---

## 10. Validation Command (exact)

From repository root (`tsyganenko`):

```bash
.venv/bin/python -m pytest -v tests/test_tracer.py
```

Optional import sanity check (must succeed per policy):

```bash
.venv/bin/python -c "import src.tracer"
```

If the tracer’s public API is in a submodule, adjust the import check to the exact module path used by the tests (the tests are the source of truth).

---

## 11. Known Limitations

1. **Model realism not verified here.** These tests verify the tracer’s numerical behavior using **analytical** (dipole) and synthetic fields. They do not validate tracing correctness under full **IGRF + Tsyganenko T96/TS04** fields. Those require separate verification against:
   - IAGA synthetic values for IGRF (see IGRF verification report, forthcoming),
   - GEOPACK Fortran reference outputs for T96 (T96 verification report, forthcoming).

2. **GSM vs GEO alignment in dipole test.** The analytical dipole test assumes a dipole aligned with the simulation’s \(z\) axis. This is appropriate for a synthetic dipole field evaluator but does not test coordinate transforms (GEO↔GSM). Coordinate transform verification belongs in `src/coords/` reports.

3. **Termination interpolation details.** If the tracer terminates by “first point inside boundary” without interpolating to the sphere, the radius error tolerance may need to be relaxed, and the test should instead verify monotonic crossing and bounded overshoot. The current acceptance criteria assume either interpolation or sufficiently small final step.

4. **GPU determinism.** If the tracer runs on GPU, floating-point reductions and control flow can introduce small nondeterminism. The tests are written to tolerate small numerical differences but do not quantify run-to-run variability across devices/drivers.

5. **No performance verification.** This report does not benchmark throughput (lines/sec) or GPU occupancy. Performance belongs in `bench/` and is not a correctness claim.

6. **No topology classification.** The tests do not classify lines as open/closed under realistic magnetospheric conditions (requires magnetopause model and external field). Only boundary termination mechanics are checked.

---

## Related Documents

- [Project Specification](../../project_spec.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)
- [IGRF Theory](../theory/igrf.md)
- [Tsyganenko Models Theory (T96)](../theory/tsyganenko_models.md)
- `docs/verification/field_line_tracing_verification.md` (forthcoming; this document supersedes/fulfills that intent if adopted)
- `docs/impl/tracer.md` (forthcoming)
